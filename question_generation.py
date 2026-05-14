from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Literal
import json
import random
import re
import hashlib

import numpy as np
import pandas as pd
import requests

Answer = Literal["yes", "no", "idk"]

@dataclass(frozen=True)
class EdgeRecord:
    gene1: str
    gene2: str
    species: str
    source: str
    pathway_id: Optional[str]
    pathway_name: Optional[str]
    pathway_description: Optional[str]
    edge_score: Optional[float]
    edge_subtype: Optional[str]
    complex_flag: Optional[bool]
    directed: bool


def _clean_gene(x: Any) -> str:
    return str(x).strip().upper()


def _json_safe(x: Any) -> Any:
    if isinstance(x, (list, tuple, dict, set)):
        pass
    else:
        try:
            if pd.isna(x):
                return None
        except Exception:
            pass
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_json_safe(v) for v in x]
    return x


def _qid(prefix: str, *parts: Any) -> str:
    raw = "|".join(map(str, parts))
    h = hashlib.md5(raw.encode()).hexdigest()[:12]
    return f"{prefix}_{h}"


def make_question(
    *,
    question_id: str,
    task_type: str,
    question: str,
    answer: Answer | str,
    relation_type: str,
    evidence_source: str,
    gene1: Optional[str] = None,
    gene2: Optional[str] = None,
    cell_type: Optional[str] = None,
    label_confidence: Literal["high", "medium", "low"] = "medium",
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    md = {
        "gene1": gene1,
        "gene2": gene2,
        "cell_type": cell_type,
        "relation_type": relation_type,
        "evidence_source": evidence_source,
        **(metadata or {}),
    }
    return _json_safe({
        "question_id": question_id,
        "task_type": task_type,
        "question": question,
        "answer": {
            "answer": answer,
            "label_confidence": label_confidence,
        },
        "metadata": md,
        "output_schema": {
            "answer": ["yes", "no", "idk"],
            "confidence": "float between 0 and 1",
            "reasoning_summary": "max 3 sentences",
        },
    })


def load_edge_csv(path: str | Path, *, reactome: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"GeneName1", "GeneName2", "score", "pathway"}
    if reactome:
        required.add("complex")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    return df


def canonicalise_undirected_edges(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    a = df["gene1"].astype(str)
    b = df["gene2"].astype(str)
    df["gene_lo"] = a.where(a <= b, b)
    df["gene_hi"] = b.where(a <= b, a)

    sort_cols = ["source", "pathway_id", "gene_lo", "gene_hi"]
    if "edge_score" in df.columns:
        sort_cols.append("edge_score")
        ascending = [True, True, True, True, False]
    else:
        ascending = True

    df = df.sort_values(sort_cols, ascending=ascending)
    df = df.drop_duplicates(
        subset=["source", "pathway_id", "gene_lo", "gene_hi"],
        keep="first",
    )
    df["gene1"] = df["gene_lo"]
    df["gene2"] = df["gene_hi"]
    return df.drop(columns=["gene_lo", "gene_hi"]).reset_index(drop=True)


def normalise_kegg_edges(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "gene1": df["GeneName1"].map(_clean_gene),
        "gene2": df["GeneName2"].map(_clean_gene),
        "species": "human",
        "source": "KEGG",
        "pathway_id": df["pathway"].astype(str),
        "pathway_name": None,
        "pathway_description": None,
        "edge_score": pd.to_numeric(df["score"], errors="coerce"),
        "edge_subtype": "pathway_association",
        "complex_flag": None,
        "directed": False,
    })
    out = out[(out["gene1"] != "") & (out["gene2"] != "") & (out["gene1"] != out["gene2"])]
    return canonicalise_undirected_edges(out)


def normalise_reactome_edges(df: pd.DataFrame) -> pd.DataFrame:
    complex_flag = (
        pd.to_numeric(df["complex"], errors="coerce")
        .fillna(0)
        .astype(int)
        .astype(bool)
    )
    out = pd.DataFrame({
        "gene1": df["GeneName1"].map(_clean_gene),
        "gene2": df["GeneName2"].map(_clean_gene),
        "species": "human",
        "source": "Reactome",
        "pathway_id": df["pathway"].astype(str),
        "pathway_name": None,
        "pathway_description": None,
        "edge_score": pd.to_numeric(df["score"], errors="coerce"),
        "edge_subtype": complex_flag.map(
            lambda x: "protein_complex_or_physical_module" if x else "broader_functional_association"
        ),
        "complex_flag": complex_flag,
        "directed": False,
    })
    out = out[(out["gene1"] != "") & (out["gene2"] != "") & (out["gene1"] != out["gene2"])]
    return canonicalise_undirected_edges(out)


def fetch_kegg_human_pathways(timeout: int = 30) -> pd.DataFrame:
    url = "https://rest.kegg.jp/list/pathway/hsa"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    rows = []
    for line in resp.text.splitlines():
        if not line.strip():
            continue
        left, right = line.split("\t", maxsplit=1)
        pathway_id = left.replace("path:", "").strip()
        pathway_name = re.sub(r"\s*-\s*Homo sapiens.*$", "", right).strip()
        rows.append({
            "pathway_id": pathway_id,
            "pathway_name": pathway_name,
            "pathway_description": None,
        })
    return pd.DataFrame(rows)


_CONN_RE = re.compile(r"^CONN_(hsa\d{5})_(hsa\d{5})$")


def enrich_kegg_pathways(edges: pd.DataFrame, kegg_meta: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    out = edges.drop(columns=["pathway_name", "pathway_description"], errors="ignore").copy()
    conn_parts = out["pathway_id"].astype(str).str.extract(_CONN_RE)
    out["pathway_id_1"] = conn_parts[0]
    out["pathway_id_2"] = conn_parts[1]
    out["pathway_kind"] = out["pathway_id_1"].notna().map({True: "connection", False: "single"})

    if kegg_meta is None:
        try:
            kegg_meta = fetch_kegg_human_pathways()
        except Exception:
            kegg_meta = pd.DataFrame(columns=["pathway_id", "pathway_name", "pathway_description"])

    meta = kegg_meta[["pathway_id", "pathway_name", "pathway_description"]].drop_duplicates()
    out = out.merge(
        meta.rename(columns={"pathway_name": "single_name", "pathway_description": "single_description"}),
        on="pathway_id",
        how="left",
    )
    out = out.merge(
        meta[["pathway_id", "pathway_name"]].rename(columns={"pathway_id": "pathway_id_1", "pathway_name": "pathway_name_1"}),
        on="pathway_id_1",
        how="left",
    ).merge(
        meta[["pathway_id", "pathway_name"]].rename(columns={"pathway_id": "pathway_id_2", "pathway_name": "pathway_name_2"}),
        on="pathway_id_2",
        how="left",
    )
    conn_name = (
        "Connection between "
        + out["pathway_name_1"].fillna(out["pathway_id_1"])
        + " and "
        + out["pathway_name_2"].fillna(out["pathway_id_2"])
    )
    out["pathway_name"] = out["single_name"].where(out["pathway_kind"] == "single", conn_name)
    out["pathway_description"] = out["single_description"].where(
        out["pathway_kind"] == "single", "Cross-pathway connection"
    )
    return out.drop(columns=["single_name", "single_description"])


def enrich_reactome_groups(edges: pd.DataFrame) -> pd.DataFrame:
    out = edges.copy()
    out["pathway_kind"] = "reactome_group"
    out["pathway_id_1"] = None
    out["pathway_id_2"] = None
    out["pathway_name_1"] = None
    out["pathway_name_2"] = None
    out["pathway_name"] = out["pathway_id"].astype(str)
    out["pathway_description"] = "Reactome-derived functional group; pathway_id may be an internal grouping label"
    return out


def kegg_context_text(row: pd.Series) -> str:
    if row.get("pathway_kind") == "connection":
        left = row.get("pathway_name_1") or row.get("pathway_id_1") or "unknown pathway"
        right = row.get("pathway_name_2") or row.get("pathway_id_2") or "unknown pathway"
        return f"at the interface between the human pathways '{left}' and '{right}'"
    pathway_name = row.get("pathway_name") or row.get("pathway_id") or "unknown pathway"
    return f"in the human pathway '{pathway_name}'"


def _edge_metadata(row: pd.Series, *, evidence_source: Optional[str] = None, extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    md = {
        "source": evidence_source or row.get("source"),
        "pathway_id": row.get("pathway_id"),
        "pathway_name": row.get("pathway_name"),
        "pathway_description": row.get("pathway_description"),
        "pathway_kind": row.get("pathway_kind"),
        "pathway_id_1": row.get("pathway_id_1"),
        "pathway_id_2": row.get("pathway_id_2"),
        "pathway_name_1": row.get("pathway_name_1"),
        "pathway_name_2": row.get("pathway_name_2"),
        "edge_score": row.get("edge_score"),
        "edge_subtype": row.get("edge_subtype"),
        "complex_flag": row.get("complex_flag"),
        "directed": row.get("directed"),
    }
    if extra:
        md.update(extra)
    return md


# -----------------------------------------------------------------------------
# Biology-facing question generation
# -----------------------------------------------------------------------------

def make_curated_edge_questions(row: pd.Series) -> list[dict[str, Any]]:
    """Positive biology-facing questions for observed KEGG/Reactome edges.

    The question asks whether a biological relationship plausibly exists, not
    whether an exact edge is present in the loaded CSV. Metadata records that the
    label is supported by curated pathway evidence.
    """
    gene1, gene2, source = row["gene1"], row["gene2"], row["source"]
    base_md = _edge_metadata(row, extra={"support_type": "curated_positive_edge"})
    qs: list[dict[str, Any]] = []

    qs.append(make_question(
        question_id=_qid("broad_assoc_pos", source, row.get("pathway_id"), gene1, gene2),
        task_type="broad_functional_association",
        question=(
            f"Are the human genes {gene1} and {gene2} biologically linked through a shared pathway, "
            f"molecular function, or regulatory process? Answer yes, no, or idk."
        ),
        answer="yes",
        relation_type="broad_functional_association",
        evidence_source=source,
        gene1=gene1,
        gene2=gene2,
        label_confidence="medium",
        metadata=base_md,
    ))

    if source == "KEGG":
        context = kegg_context_text(row)
        qs.append(make_question(
            question_id=_qid("context_assoc_pos", source, row.get("pathway_id"), gene1, gene2),
            task_type="contextual_pathway_association",
            question=(
                f"{context}, are {gene1} and {gene2} likely to be biologically related through "
                f"that pathway context? Answer yes, no, or idk."
            ),
            answer="yes",
            relation_type="contextual_pathway_association",
            evidence_source="KEGG",
            gene1=gene1,
            gene2=gene2,
            label_confidence="medium",
            metadata=base_md,
        ))

    if source == "Reactome":
        same_complex = bool(row.get("complex_flag"))
        qs.append(make_question(
            question_id=_qid("direct_tight_rel", source, row.get("pathway_id"), gene1, gene2),
            task_type="direct_or_tightly_coupled_relationship",
            question=(
                f"Are {gene1} and {gene2} likely to have a direct or tightly coupled biological relationship, "
                f"such as physical interaction, same molecular complex membership, or immediate functional coupling? "
                f"Answer yes, no, or idk."
            ),
            answer="yes" if same_complex else "idk",
            relation_type="direct_or_tightly_coupled_relationship",
            evidence_source="Reactome",
            gene1=gene1,
            gene2=gene2,
            label_confidence="medium" if same_complex else "low",
            metadata=base_md,
        ))

    return qs


def build_pair_sets(edges: pd.DataFrame) -> dict[str, set[tuple[str, str]]]:
    edge_pairs = {tuple(sorted((r.gene1, r.gene2))) for r in edges.itertuples(index=False)}
    by_source = {}
    for source, group in edges.groupby("source"):
        by_source[source] = {tuple(sorted((r.gene1, r.gene2))) for r in group.itertuples(index=False)}
    return {"all": edge_pairs, **by_source}


def sample_global_non_edges(edges: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Random gene pairs with no loaded KEGG/Reactome edge.

    These are used as approximate broad-biological negatives. This is not a proof
    that no relationship exists anywhere; label confidence is therefore medium.
    """
    rng = random.Random(seed)
    genes = sorted(set(edges["gene1"]).union(edges["gene2"]))
    edge_set = build_pair_sets(edges)["all"]
    rows = []
    seen = set()
    attempts, max_attempts = 0, max(1000, 100 * n)
    while len(rows) < n and attempts < max_attempts:
        attempts += 1
        g1, g2 = sorted(rng.sample(genes, 2))
        pair = (g1, g2)
        if pair in edge_set or pair in seen:
            continue
        seen.add(pair)
        rows.append({
            "gene1": g1,
            "gene2": g2,
            "negative_type": "global_approximate_non_association",
            "answer": "no",
            "label_confidence": "medium",
            "source": "combined_curated_absence",
            "reason": "Random gene pair with no KEGG/Reactome edge in the loaded curated sources; treated as approximate non-association, not proof of impossibility.",
        })
    return pd.DataFrame(rows)


def sample_same_group_non_edges(
    edges: pd.DataFrame,
    n_per_group: int = 10,
    seed: int = 0,
    answer_for_broad_biology: Answer = "idk",
) -> pd.DataFrame:
    """Hard ambiguous pairs: same pathway/group but no direct edge in that group.

    These should generally not be labelled as biological negatives. They are
    useful for teaching/requiring uncertainty.
    """
    if n_per_group <= 0:
        return pd.DataFrame()
    rng = random.Random(seed)
    group_edge_set = {
        (r.source, str(r.pathway_id), *sorted((r.gene1, r.gene2)))
        for r in edges.itertuples(index=False)
    }
    rows = []
    for (source, pathway_id), group in edges.groupby(["source", "pathway_id"], dropna=False):
        genes = sorted(set(group["gene1"]).union(group["gene2"]))
        if len(genes) < 3:
            continue
        sampled = set()
        attempts, max_attempts = 0, 50 * n_per_group
        while len(sampled) < n_per_group and attempts < max_attempts:
            attempts += 1
            g1, g2 = sorted(rng.sample(genes, 2))
            key = (source, str(pathway_id), g1, g2)
            if key in group_edge_set or key in sampled:
                continue
            sampled.add(key)
            row0 = group.iloc[0]
            rows.append({
                "gene1": g1,
                "gene2": g2,
                "source": source,
                "pathway_id": pathway_id,
                "pathway_name": row0.get("pathway_name"),
                "pathway_description": row0.get("pathway_description"),
                "pathway_kind": row0.get("pathway_kind"),
                "pathway_id_1": row0.get("pathway_id_1"),
                "pathway_id_2": row0.get("pathway_id_2"),
                "pathway_name_1": row0.get("pathway_name_1"),
                "pathway_name_2": row0.get("pathway_name_2"),
                "negative_type": "same_group_non_edge_ambiguous",
                "broad_biology_answer": answer_for_broad_biology,
                "label_confidence": "low" if answer_for_broad_biology == "idk" else "medium",
                "reason": "Genes occur in the same pathway/group but are not directly connected in the derived edge list; biological relationship is ambiguous without further evidence.",
            })
    return pd.DataFrame(rows)


def non_edges_to_questions(non_edges: pd.DataFrame) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for _, row in non_edges.iterrows():
        gene1, gene2 = row["gene1"], row["gene2"]
        neg_type = row.get("negative_type")
        if neg_type == "global_approximate_non_association":
            items.append(make_question(
                question_id=_qid("global_broad_nonassoc", gene1, gene2),
                task_type="broad_functional_association",
                question=(
                    f"Are the human genes {gene1} and {gene2} biologically linked through a shared pathway, "
                    f"molecular function, or regulatory process? Answer yes, no, or idk."
                ),
                answer="no",
                relation_type="broad_functional_association",
                evidence_source="combined_curated_absence",
                gene1=gene1,
                gene2=gene2,
                label_confidence="medium",
                metadata={"negative_type": neg_type, "reason": row.get("reason")},
            ))
        elif neg_type == "same_group_non_edge_ambiguous":
            source = row.get("source")
            if source == "KEGG":
                context = kegg_context_text(row)
                q = (
                    f"{context}, {gene1} and {gene2} occur in the same pathway context, but the loaded sources "
                    f"do not provide a direct edge between them. Are they biologically linked in a broader sense? "
                    f"Answer yes, no, or idk."
                )
                task = "ambiguous_contextual_pathway_association"
            else:
                q = (
                    f"{gene1} and {gene2} occur in the same {source}-derived pathway/group, but the loaded sources "
                    f"do not provide a direct edge between them. Are they biologically linked in a broader sense? "
                    f"Answer yes, no, or idk."
                )
                task = "ambiguous_broad_functional_association"

            items.append(make_question(
                question_id=_qid("same_group_biology_ambig", source, row.get("pathway_id"), gene1, gene2),
                task_type=task,
                question=q,
                answer=row.get("broad_biology_answer", "idk"),
                relation_type="broad_functional_association",
                evidence_source=str(source),
                gene1=gene1,
                gene2=gene2,
                label_confidence=row.get("label_confidence", "low"),
                metadata=_json_safe(row.to_dict()),
            ))
    return items


def dataframe_to_positive_questions(edges: pd.DataFrame, max_edges: Optional[int] = None, seed: int = 0) -> list[dict[str, Any]]:
    df = edges
    if max_edges is not None and len(df) > max_edges:
        df = df.sample(n=max_edges, random_state=seed)
    items: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        items.extend(make_curated_edge_questions(row))
    return items


def generate_candidate_neighbour_questions(
    edges: pd.DataFrame,
    n_distractors: int = 4,
    max_questions_per_group: int = 25,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Optional closed-book graph membership MCQ generator.

    Kept for later RAG/debugging only. Excluded by default because the main
    biology benchmark should not ask whether a pair is present in the loaded CSV.
    """
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for (source, pathway_id), group in edges.groupby(["source", "pathway_id"], dropna=False):
        genes = sorted(set(group["gene1"]).union(group["gene2"]))
        if len(genes) < n_distractors + 2:
            continue
        neighbours = {g: set() for g in genes}
        for _, row in group.iterrows():
            neighbours[row["gene1"]].add(row["gene2"])
            neighbours[row["gene2"]].add(row["gene1"])
        row0 = group.iloc[0]
        candidate_genes = genes[:]
        rng.shuffle(candidate_genes)
        made = 0
        for gene in candidate_genes:
            true_neighbours = sorted(neighbours[gene])
            if not true_neighbours:
                continue
            correct = rng.choice(true_neighbours)
            distractor_pool = [g for g in genes if g != gene and g != correct and g not in neighbours[gene]]
            if len(distractor_pool) < n_distractors:
                continue
            options = [correct] + rng.sample(distractor_pool, n_distractors)
            rng.shuffle(options)
            if source == "KEGG":
                context = kegg_context_text(row0)
                q = f"{context}, which listed gene is directly connected to {gene} in the loaded derived KEGG graph? Options: {', '.join(options)}"
            else:
                q = f"Which listed gene is directly connected to {gene} in this loaded Reactome-derived group? Options: {', '.join(options)}"
            items.append(make_question(
                question_id=_qid("candidate_neighbour", source, pathway_id, gene, correct, *options),
                task_type="candidate_neighbour_direct_graph_edge",
                question=q,
                answer=correct,
                relation_type="direct_derived_graph_neighbour",
                evidence_source=str(source),
                gene1=gene,
                gene2=correct,
                label_confidence="medium",
                metadata={"source": source, "pathway_id": pathway_id, "options": options, "requires_graph_membership": True},
            ))
            made += 1
            if made >= max_questions_per_group:
                break
    return items


# -----------------------------------------------------------------------------
# Perturbation / expression questions
# -----------------------------------------------------------------------------

def _label_from_abs_value(value: float, yes_threshold: float, no_threshold: float) -> tuple[Answer, str]:
    v = abs(float(value))
    if v >= yes_threshold:
        return "yes", "high"
    if v <= no_threshold:
        return "no", "high"
    return "idk", "low"


def make_basal_coexpression_questions(
    control_expr: pd.DataFrame,
    *,
    cell_type: str,
    n_pairs: int = 1000,
    method: str = "spearman",
    yes_threshold: float = 0.5,
    no_threshold: float = 0.1,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """control_expr: cells x genes matrix. Use only on reasonably filtered genes."""
    corr = control_expr.corr(method=method, min_periods=10)
    genes = list(corr.columns)
    rng = random.Random(seed)
    all_pairs = [(genes[i], genes[j]) for i in range(len(genes)) for j in range(i + 1, len(genes))]
    rng.shuffle(all_pairs)
    items = []
    for g1, g2 in all_pairs[:min(n_pairs, len(all_pairs))]:
        value = corr.loc[g1, g2]
        if pd.isna(value):
            continue
        answer, conf = _label_from_abs_value(value, yes_threshold, no_threshold)
        items.append(make_question(
            question_id=_qid("basal_coexpr", cell_type, g1, g2, round(float(value), 4)),
            task_type="basal_coexpression",
            question=(
                f"In unperturbed {cell_type} cells, are {g1} and {g2} strongly co-expressed at baseline? "
                f"Answer yes, no, or idk."
            ),
            answer=answer,
            relation_type="basal_coexpression",
            evidence_source="control_expression_matrix",
            gene1=g1,
            gene2=g2,
            cell_type=cell_type,
            label_confidence=conf,
            metadata={"basal_correlation": float(value), "correlation_method": method, "yes_threshold": yes_threshold, "no_threshold": no_threshold},
        ))
    return items


def compute_signed_mean_response_from_anndata(
    adata: Any,
    *,
    perturbation_col: str,
    control_label: str,
    layer: Optional[str] = None,
    genes: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Return perturbations x genes signed mean-shift matrix from an AnnData object.

    Assumes adata.obs[perturbation_col] labels perturbation identity and control_label identifies controls.
    """
    try:
        import scipy.sparse as sp
    except Exception:
        sp = None
    X = adata.layers[layer] if layer is not None else adata.X
    var_names = np.array(adata.var_names.astype(str))
    if genes is not None:
        keep = np.isin(var_names, genes)
        X = X[:, keep]
        var_names = var_names[keep]
    labels = adata.obs[perturbation_col].astype(str).to_numpy()
    if control_label not in set(labels):
        raise ValueError(f"control_label={control_label!r} not found in adata.obs[{perturbation_col!r}]")

    def mean_rows(mask):
        sub = X[mask]
        if sp is not None and sp.issparse(sub):
            return np.asarray(sub.mean(axis=0)).ravel()
        return np.asarray(sub).mean(axis=0)

    control_mean = mean_rows(labels == control_label)
    rows = []
    idx = []
    for pert in sorted(set(labels)):
        if pert == control_label:
            continue
        rows.append(mean_rows(labels == pert) - control_mean)
        idx.append(str(pert).upper())
    return pd.DataFrame(np.vstack(rows), index=idx, columns=[str(v).upper() for v in var_names])


def make_response_coregulation_questions(
    response_df: pd.DataFrame,
    *,
    cell_type: str,
    n_pairs: int = 1000,
    method: str = "pearson",
    yes_threshold: float = 0.5,
    no_threshold: float = 0.1,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """response_df: perturbations x genes matrix of response scores, e.g. signed mean shifts."""
    corr = response_df.corr(method=method, min_periods=5)
    genes = list(corr.columns)
    rng = random.Random(seed)
    all_pairs = [(genes[i], genes[j]) for i in range(len(genes)) for j in range(i + 1, len(genes))]
    rng.shuffle(all_pairs)
    items = []
    for g1, g2 in all_pairs[:min(n_pairs, len(all_pairs))]:
        value = corr.loc[g1, g2]
        if pd.isna(value):
            continue
        answer, conf = _label_from_abs_value(value, yes_threshold, no_threshold)
        items.append(make_question(
            question_id=_qid("response_coreg", cell_type, g1, g2, round(float(value), 4)),
            task_type="perturbation_response_coregulation",
            question=(
                f"Across perturbations in {cell_type} cells, do {g1} and {g2} show correlated transcriptional responses? "
                f"Answer yes, no, or idk."
            ),
            answer=answer,
            relation_type="perturbation_response_coregulation",
            evidence_source="perturbation_response_matrix",
            gene1=g1,
            gene2=g2,
            cell_type=cell_type,
            label_confidence=conf,
            metadata={"response_correlation": float(value), "correlation_method": method, "yes_threshold": yes_threshold, "no_threshold": no_threshold},
        ))
    return items


def make_directed_perturbation_effect_questions(
    response_df: pd.DataFrame,
    *,
    cell_type: str,
    n_pairs: int = 1000,
    yes_threshold: float = 0.5,
    no_threshold: float = 0.05,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """response_df index should be perturbation gene symbols where possible; columns are response genes."""
    rng = random.Random(seed)
    perts = [str(x).upper() for x in response_df.index]
    response_df = response_df.copy()
    response_df.index = perts
    response_df.columns = [str(c).upper() for c in response_df.columns]
    possible = [(p, g) for p in response_df.index for g in response_df.columns if p != g]
    rng.shuffle(possible)
    items = []
    for pert, target in possible[:min(n_pairs, len(possible))]:
        value = response_df.loc[pert, target]
        if pd.isna(value):
            continue
        answer, conf = _label_from_abs_value(value, yes_threshold, no_threshold)
        items.append(make_question(
            question_id=_qid("directed_pert_effect", cell_type, pert, target, round(float(value), 4)),
            task_type="directed_perturbation_effect",
            question=(
                f"In {cell_type} Perturb-seq data, does perturbing {pert} substantially change {target} expression? "
                f"Answer yes, no, or idk."
            ),
            answer=answer,
            relation_type="directed_perturbation_effect",
            evidence_source="perturbation_response_matrix",
            gene1=pert,
            gene2=target,
            cell_type=cell_type,
            label_confidence=conf,
            metadata={"response_value": float(value), "effect_measure": "signed_mean_shift", "yes_threshold_abs": yes_threshold, "no_threshold_abs": no_threshold},
        ))
    return items


# -----------------------------------------------------------------------------
# Build helpers
# -----------------------------------------------------------------------------

def build_curated_edges(
    kegg_csv: str | Path,
    reactome_csv: str | Path,
    *,
    kegg_meta: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    kegg_raw = load_edge_csv(kegg_csv)
    reactome_raw = load_edge_csv(reactome_csv, reactome=True)
    kegg_edges = enrich_kegg_pathways(normalise_kegg_edges(kegg_raw), kegg_meta=kegg_meta)
    reactome_edges = enrich_reactome_groups(normalise_reactome_edges(reactome_raw))
    return pd.concat([kegg_edges, reactome_edges], ignore_index=True)


def build_all_questions(
    kegg_csv: str | Path,
    reactome_csv: str | Path,
    *,
    global_negative_n: int = 5000,
    same_group_negative_per_group: int = 0,
    max_positive_edges: Optional[int] = 25000,
    include_neighbour_mcq: bool = False,
    max_neighbour_questions_per_group: int = 10,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    edges = build_curated_edges(kegg_csv, reactome_csv)
    positive_questions = dataframe_to_positive_questions(edges, max_edges=max_positive_edges, seed=seed)
    global_negs = sample_global_non_edges(edges, n=global_negative_n, seed=seed)
    same_group_negs = sample_same_group_non_edges(edges, n_per_group=same_group_negative_per_group, seed=seed)
    neg_parts = [x for x in [global_negs, same_group_negs] if len(x) > 0]
    neg_df = pd.concat(neg_parts, ignore_index=True) if neg_parts else pd.DataFrame()
    negative_questions = non_edges_to_questions(neg_df)
    neighbour_questions = []
    if include_neighbour_mcq:
        neighbour_questions = generate_candidate_neighbour_questions(edges, seed=seed, max_questions_per_group=max_neighbour_questions_per_group)
    questions = positive_questions + negative_questions + neighbour_questions
    return edges, neg_df, questions


# -----------------------------------------------------------------------------
# I/O and system prompt
# -----------------------------------------------------------------------------

def write_jsonl(items: list[dict[str, Any]], output_path: str | Path) -> None:
    with open(output_path, "w") as f:
        for item in items:
            f.write(json.dumps(_json_safe(item), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


SYSTEM_PROMPT_FOR_VANILLA_LLM = """You are answering biological gene-pair questions.

Answer the biological question itself, not whether a pair appears in any particular dataset.
Use your biological knowledge, but be conservative.
If the relationship is well established, answer yes.
If the relationship is unlikely or there is no meaningful known relationship, answer no.
If the evidence is uncertain, context-dependent, or you cannot distinguish broad pathway association from direct interaction, answer idk.

Important distinctions:
- Shared pathway association does not necessarily imply direct regulation.
- Co-expression does not imply physical interaction.
- Same pathway does not necessarily mean same molecular complex.
- Absence from a database is not proof that a biological relationship does not exist.
- Basal co-expression means genes covary across unperturbed cells.
- Perturbation-response coregulation means genes respond similarly across perturbations.
- Perturbation evidence is usually stronger than basal correlation for functional coupling.
- Cell-type-specific evidence should be weighted more strongly than generic human pathway knowledge.

Return valid JSON only:
{
  "answer": "yes" | "no" | "idk",
  "confidence": number between 0 and 1,
  "reasoning_summary": "at most three sentences"
}
"""


def extract_model_answer(text: str) -> dict[str, Any]:
    valid = {"yes", "no", "idk"}
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {"answer": "parse_error", "confidence": None, "reasoning_summary": text[:500]}
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"answer": "parse_error", "confidence": None, "reasoning_summary": text[:500]}
    ans = str(obj.get("answer", "")).lower().strip()
    if ans not in valid:
        ans = "parse_error"
    try:
        conf = float(obj.get("confidence"))
    except Exception:
        conf = None
    return {"answer": ans, "confidence": conf, "reasoning_summary": str(obj.get("reasoning_summary", ""))}


# -----------------------------------------------------------------------------
# Sampling utilities for diagnostic, realistic-evaluation, and SFT-style sets
# -----------------------------------------------------------------------------

DEFAULT_REALISTIC_ANSWER_DISTRIBUTION: dict[str, float] = {
    "yes": 0.20,
    "no": 0.65,
    "idk": 0.15,
}

DEFAULT_REALISTIC_TASK_MIXTURE: dict[str, float] = {
    "broad_functional_association": 0.55,
    "contextual_pathway_association": 0.15,
    "direct_or_tightly_coupled_relationship": 0.15,
    "ambiguous_broad_functional_association": 0.10,
    "ambiguous_contextual_pathway_association": 0.05,
}

DEFAULT_REALISTIC_TASK_ANSWER_MIXTURE: dict[str, dict[str, Any]] = {
    "broad_functional_association": {
        "weight": 0.55,
        "answers": {"yes": 0.25, "no": 0.75},
    },
    "contextual_pathway_association": {
        "weight": 0.15,
        "answers": {"yes": 1.00},
    },
    "direct_or_tightly_coupled_relationship": {
        "weight": 0.15,
        "answers": {"yes": 0.35, "idk": 0.65},
    },
    "ambiguous_broad_functional_association": {
        "weight": 0.10,
        "answers": {"idk": 1.00},
    },
    "ambiguous_contextual_pathway_association": {
        "weight": 0.05,
        "answers": {"idk": 1.00},
    },
}


def get_gold_answer(q: dict[str, Any]) -> str:
    return str(q.get("answer", {}).get("answer", "")).lower().strip()


def get_task_type(q: dict[str, Any]) -> str:
    return str(q.get("task_type", ""))


def summarise_questions(questions: list[dict[str, Any]]) -> pd.DataFrame:
    rows = [
        {
            "task_type": get_task_type(q),
            "answer": get_gold_answer(q),
            "relation_type": q.get("metadata", {}).get("relation_type"),
            "evidence_source": q.get("metadata", {}).get("evidence_source"),
        }
        for q in questions
    ]
    if not rows:
        return pd.DataFrame(columns=["task_type", "answer", "n"])
    df = pd.DataFrame(rows)
    return (
        df.groupby(["task_type", "answer"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values(["task_type", "answer"])
        .reset_index(drop=True)
    )


def answer_distribution(questions: list[dict[str, Any]], *, normalise: bool = True) -> pd.Series:
    s = pd.Series([get_gold_answer(q) for q in questions], dtype="object").value_counts()
    if normalise and s.sum() > 0:
        return s / s.sum()
    return s


def _normalise_weights(weights: dict[str, float], *, name: str) -> dict[str, float]:
    clean = {str(k): float(v) for k, v in weights.items() if float(v) > 0}
    total = sum(clean.values())
    if total <= 0:
        raise ValueError(f"{name} weights must sum to a positive value.")
    return {k: v / total for k, v in clean.items()}


def _sample_from_pool(
    pool: list[dict[str, Any]],
    n: int,
    rng: random.Random,
    *,
    allow_replacement: bool = False,
) -> list[dict[str, Any]]:
    if n <= 0 or not pool:
        return []
    if allow_replacement:
        return [rng.choice(pool) for _ in range(n)]
    return rng.sample(pool, min(n, len(pool)))


def _allocate_counts(weights: dict[str, float], n_total: int) -> dict[str, int]:
    if n_total < 0:
        raise ValueError("n_total must be non-negative.")
    weights = _normalise_weights(weights, name="allocation")
    raw = {k: v * n_total for k, v in weights.items()}
    counts = {k: int(np.floor(v)) for k, v in raw.items()}
    remainder = n_total - sum(counts.values())
    order = sorted(raw, key=lambda k: (raw[k] - counts[k], weights[k]), reverse=True)
    for k in order[:remainder]:
        counts[k] += 1
    return counts


def sample_questions_balanced_by_answer(
    questions: list[dict[str, Any]],
    *,
    n_per_answer: int,
    answers: tuple[str, ...] = ("yes", "no", "idk"),
    seed: int = 0,
    allow_replacement: bool = False,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_answer: dict[str, list[dict[str, Any]]] = {a: [] for a in answers}
    for q in questions:
        ans = get_gold_answer(q)
        if ans in by_answer:
            by_answer[ans].append(q)

    sampled: list[dict[str, Any]] = []
    for ans in answers:
        sampled.extend(_sample_from_pool(by_answer[ans], n_per_answer, rng, allow_replacement=allow_replacement))
    rng.shuffle(sampled)
    return sampled


def sample_questions_by_answer_distribution(
    questions: list[dict[str, Any]],
    *,
    answer_distribution: dict[str, float] = DEFAULT_REALISTIC_ANSWER_DISTRIBUTION,
    n_total: int,
    seed: int = 0,
    allow_replacement: bool = False,
    top_up: bool = True,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    weights = _normalise_weights(answer_distribution, name="answer_distribution")
    counts = _allocate_counts(weights, n_total)

    by_answer: dict[str, list[dict[str, Any]]] = {ans: [] for ans in counts}
    for q in questions:
        ans = get_gold_answer(q)
        if ans in by_answer:
            by_answer[ans].append(q)

    sampled: list[dict[str, Any]] = []
    used_ids: set[int] = set()
    for ans, n in counts.items():
        part = _sample_from_pool(by_answer.get(ans, []), n, rng, allow_replacement=allow_replacement)
        sampled.extend(part)
        if not allow_replacement:
            used_ids.update(id(q) for q in part)

    if top_up and len(sampled) < n_total and not allow_replacement:
        pool = [q for q in questions if id(q) not in used_ids and get_gold_answer(q) in weights]
        sampled.extend(_sample_from_pool(pool, n_total - len(sampled), rng, allow_replacement=False))

    rng.shuffle(sampled)
    return sampled[:n_total]


def sample_questions_by_task_mixture(
    questions: list[dict[str, Any]],
    *,
    task_mixture: dict[str, float] = DEFAULT_REALISTIC_TASK_MIXTURE,
    n_total: int,
    seed: int = 0,
    allow_replacement: bool = False,
    top_up: bool = True,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    weights = _normalise_weights(task_mixture, name="task_mixture")
    counts = _allocate_counts(weights, n_total)

    by_task: dict[str, list[dict[str, Any]]] = {task: [] for task in counts}
    for q in questions:
        task = get_task_type(q)
        if task in by_task:
            by_task[task].append(q)

    sampled: list[dict[str, Any]] = []
    used_ids: set[int] = set()
    for task, n in counts.items():
        part = _sample_from_pool(by_task.get(task, []), n, rng, allow_replacement=allow_replacement)
        sampled.extend(part)
        if not allow_replacement:
            used_ids.update(id(q) for q in part)

    if top_up and len(sampled) < n_total and not allow_replacement:
        allowed = set(weights)
        pool = [q for q in questions if id(q) not in used_ids and get_task_type(q) in allowed]
        sampled.extend(_sample_from_pool(pool, n_total - len(sampled), rng, allow_replacement=False))

    rng.shuffle(sampled)
    return sampled[:n_total]


def sample_questions_by_task_answer_mixture(
    questions: list[dict[str, Any]],
    *,
    mixture: dict[str, dict[str, Any]] = DEFAULT_REALISTIC_TASK_ANSWER_MIXTURE,
    n_total: int,
    seed: int = 0,
    allow_replacement: bool = False,
    top_up: bool = True,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    task_weights = {
        task: float(spec.get("weight", 0.0))
        for task, spec in mixture.items()
        if float(spec.get("weight", 0.0)) > 0
    }
    task_counts = _allocate_counts(task_weights, n_total)

    by_task_answer: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for q in questions:
        task = get_task_type(q)
        ans = get_gold_answer(q)
        by_task_answer.setdefault(task, {}).setdefault(ans, []).append(q)

    sampled: list[dict[str, Any]] = []
    used_ids: set[int] = set()

    for task, n_task in task_counts.items():
        answer_weights = mixture[task].get("answers", {})
        answer_counts = _allocate_counts(answer_weights, n_task)
        for ans, n_ans in answer_counts.items():
            pool = by_task_answer.get(task, {}).get(ans, [])
            part = _sample_from_pool(pool, n_ans, rng, allow_replacement=allow_replacement)
            sampled.extend(part)
            if not allow_replacement:
                used_ids.update(id(q) for q in part)

    if top_up and len(sampled) < n_total and not allow_replacement:
        allowed_tasks = set(mixture)
        allowed_pairs = {
            (task, ans)
            for task, spec in mixture.items()
            for ans in spec.get("answers", {})
        }
        pool = [
            q for q in questions
            if id(q) not in used_ids
            and get_task_type(q) in allowed_tasks
            and (get_task_type(q), get_gold_answer(q)) in allowed_pairs
        ]
        sampled.extend(_sample_from_pool(pool, n_total - len(sampled), rng, allow_replacement=False))

    rng.shuffle(sampled)
    return sampled[:n_total]


def build_training_and_eval_splits(
    questions: list[dict[str, Any]],
    *,
    train_n: int = 10000,
    realistic_eval_n: int = 2000,
    diagnostic_n_per_answer: int = 300,
    seed: int = 0,
    train_mixture: dict[str, dict[str, Any]] = DEFAULT_REALISTIC_TASK_ANSWER_MIXTURE,
    realistic_eval_answer_distribution: dict[str, float] = DEFAULT_REALISTIC_ANSWER_DISTRIBUTION,
) -> dict[str, list[dict[str, Any]]]:
    diagnostic = sample_questions_balanced_by_answer(
        questions,
        n_per_answer=diagnostic_n_per_answer,
        answers=("yes", "no", "idk"),
        seed=seed,
    )
    realistic_eval = sample_questions_by_answer_distribution(
        questions,
        answer_distribution=realistic_eval_answer_distribution,
        n_total=realistic_eval_n,
        seed=seed + 1,
    )
    realistic_train = sample_questions_by_task_answer_mixture(
        questions,
        mixture=train_mixture,
        n_total=train_n,
        seed=seed + 2,
    )
    return {
        "diagnostic_balanced": diagnostic,
        "realistic_eval": realistic_eval,
        "realistic_train": realistic_train,
    }
