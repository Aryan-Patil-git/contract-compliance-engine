"""Cross-reference and defined-term graph resolution using NetworkX."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import networkx as nx

from .schemas import Clause, ClauseType, CrossReference, ReferenceType

SECTION_REF_RE = re.compile(r"\b(?:Section|Clause|Article)\s+(\d+(?:\.\d+)*)\b", re.I)
EXHIBIT_REF_RE = re.compile(r"\b(?:Exhibit|Schedule|Annex|Appendix)\s+([A-Z0-9]+)\b", re.I)
DEF_TERM_DECL_RE = re.compile(r'["“]([A-Z][A-Za-z0-9\s-]{2,40})["”]\s+(?:means|shall\s+mean|refers\s+to)')


def extract_defined_terms(clauses: List[Clause]) -> Dict[str, Clause]:
    """Map defined terms to the clause that defines them."""
    definitions: Dict[str, Clause] = {}
    for clause in clauses:
        if clause.clause_type == ClauseType.DEFINITIONS or "means" in clause.text.lower():
            for m in DEF_TERM_DECL_RE.finditer(clause.text):
                term = m.group(1).strip()
                definitions[term] = clause
    return definitions


def build_reference_graph(clauses: List[Clause]) -> Tuple[nx.DiGraph, List[CrossReference]]:
    """Build a directed graph of section, exhibit, and definition references."""
    graph = nx.DiGraph()
    sec_map: Dict[str, Clause] = {}
    exhibit_map: Dict[str, Clause] = {}

    for c in clauses:
        graph.add_node(c.clause_id, section_no=c.section_no, clause_type=c.clause_type.value)
        sec_map[c.section_no] = c
        ex_m = re.match(r"^(?:Exhibit|Schedule|Annex|Appendix)\s+([A-Z0-9]+)", c.title, re.I)
        if ex_m:
            exhibit_map[ex_m.group(1).upper()] = c

    defined_terms = extract_defined_terms(clauses)
    references: List[CrossReference] = []
    seen_edges = set()

    for c in clauses:
        # 1. Section references
        for m in SECTION_REF_RE.finditer(c.text):
            target_sec = m.group(1).rstrip(".")
            if target_sec == c.section_no:
                continue
            key = (c.clause_id, "section", target_sec)
            if key in seen_edges:
                continue
            seen_edges.add(key)

            target_clause = sec_map.get(target_sec)
            ref = CrossReference(
                source_clause_id=c.clause_id,
                source_section=c.section_no,
                target_clause_id=target_clause.clause_id if target_clause else None,
                target_section=target_clause.section_no if target_clause else target_sec,
                target_label=f"Section {target_sec}",
                ref_type=ReferenceType.SECTION,
                resolved=target_clause is not None,
            )
            references.append(ref)
            if target_clause:
                graph.add_edge(c.clause_id, target_clause.clause_id, ref_type=ReferenceType.SECTION.value)

        # 2. Exhibit references
        for m in EXHIBIT_REF_RE.finditer(c.text):
            ex_label = m.group(1).upper()
            key = (c.clause_id, "exhibit", ex_label)
            if key in seen_edges:
                continue
            seen_edges.add(key)

            target_clause = exhibit_map.get(ex_label)
            ref = CrossReference(
                source_clause_id=c.clause_id,
                source_section=c.section_no,
                target_clause_id=target_clause.clause_id if target_clause else None,
                target_section=target_clause.section_no if target_clause else f"Exhibit {ex_label}",
                target_label=f"Exhibit {ex_label}",
                ref_type=ReferenceType.EXHIBIT,
                resolved=target_clause is not None,
            )
            references.append(ref)
            if target_clause:
                graph.add_edge(c.clause_id, target_clause.clause_id, ref_type=ReferenceType.EXHIBIT.value)

        # 3. Definition references
        for term, def_clause in defined_terms.items():
            if def_clause.clause_id == c.clause_id:
                continue
            if re.search(rf"\b{re.escape(term)}\b", c.text):
                key = (c.clause_id, "definition", def_clause.clause_id)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                ref = CrossReference(
                    source_clause_id=c.clause_id,
                    source_section=c.section_no,
                    target_clause_id=def_clause.clause_id,
                    target_section=def_clause.section_no,
                    target_label=term,
                    ref_type=ReferenceType.DEFINITION,
                    resolved=True,
                )
                references.append(ref)
                graph.add_edge(c.clause_id, def_clause.clause_id, ref_type=ReferenceType.DEFINITION.value)

    return graph, references
