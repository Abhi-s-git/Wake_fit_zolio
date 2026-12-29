import argparse
import json
import re
import time
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from pytrends.request import TrendReq


def normalize(text):
    text = str(text).lower().replace("₹", " rs ")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(
        r"\b(\d+(?:\.\d+)?)\s*k\b",
        lambda m: str(int(float(m.group(1)) * 1000)),
        text
    )
    return re.sub(
        r"\s+", " ", re.sub(r"[^\w\s]", " ", text)
    ).strip()


def distribution(values):
    values = np.asarray(values, dtype=float)
    total = values.sum()
    return values / total if total > 0 else None


def jaccard(a, b):
    a, b = set(a.split()), set(b.split())
    return len(a & b) / max(len(a | b), 1)


def load_questions(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(dict.fromkeys(
            line.strip() for line in f if line.strip()
        ))


class DemandEstimator:

    def __init__(self, config):
        self.c = config
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0"})
        self.errors = defaultdict(list)
        self.sources = {}
        self.clusters = []
        self.trends_terms = {}
        self.rejected_terms = set()
        self.model = None
        self.matching_method = "Rule-based"
        self.autocomplete_blocked = False
        self.trends_blocked = False
        self.stopwords = set(config["stopwords"])

        self.patterns = {
            name: (
                [re.compile(p, re.I) for p in data["patterns"]],
                data["priority"]
            )
            for name, data in config["intent_patterns"].items()
        }

        self.brands = [
            (
                normalize(brand),
                re.compile(r"\b" + re.escape(normalize(brand)) + r"\b")
            )
            for brand in config["brands"]
        ]

        self.excluded = [
            re.compile(p, re.I)
            for p in config.get("excluded_patterns", [])
        ]

        self.category_terms = [
            re.compile(r"\b" + re.escape(normalize(term)) + r"\b")
            for term in config.get("category_terms", [])
        ]

        if config["semantic_matching"]["enabled"]:
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(
                    config["semantic_matching"]["model"]
                )
                self.matching_method = "Semantic + rule-based"

            except Exception as exc:
                self.errors["semantic_matching"].append(
                    f"Rule-based fallback: {exc}"
                )

    @lru_cache(maxsize=20000)
    def canonical(self, text):
        text = normalize(text)

        for old, new in self.c["phrase_replacements"].items():
            text = re.sub(
                r"\b" + re.escape(old) + r"\b",
                new,
                text
            )

        return text

    @lru_cache(maxsize=20000)
    def head_term(self, text):
        text = self.canonical(text)

        return " ".join(
            word for word in text.split()
            if word not in self.stopwords
            and word not in {"rs", "inr"}
        ) or text

    @lru_cache(maxsize=20000)
    def extract_intent(self, text):
        text = self.canonical(text)

        matches = {
            name: priority
            for name, (patterns, priority) in self.patterns.items()
            if any(p.search(text) for p in patterns)
        }

        specific = {
            name for name, priority in matches.items()
            if priority > 1
        }

        intents = frozenset(
            specific or matches.keys() or {"custom"}
        )

        brands = frozenset(
            brand for brand, pattern in self.brands
            if pattern.search(text)
        )

        numbers = frozenset(
            int(value)
            for value in re.findall(r"\b\d+\b", text)
        )

        return intents, brands, numbers, max(
            matches.values(), default=1
        )

    @lru_cache(maxsize=20000)
    def embedding(self, text):
        if self.model is None:
            return None

        try:
            return self.model.encode(
                text,
                normalize_embeddings=True,
                show_progress_bar=False
            )

        except Exception as exc:
            self.errors["semantic_matching"].append(str(exc))
            self.model = None
            self.matching_method = "Rule-based fallback"
            return None

    def similarity(self, a, b):
        a, b = self.head_term(a), self.head_term(b)
        lexical = jaccard(a, b)

        if self.model is None:
            return lexical

        va, vb = self.embedding(a), self.embedding(b)

        if va is None or vb is None:
            return lexical

        semantic = float(np.dot(va, vb))

        return max(lexical, semantic) if (
            semantic >= self.c["semantic_matching"]["threshold"]
        ) else lexical

    def compatible(self, candidate, target):
        ci, cb, cn, _ = self.extract_intent(candidate)
        ti, tb, tn, _ = self.extract_intent(target)

        if ci != ti or cb != tb or cn != tn:
            return False

        candidate = self.canonical(candidate)
        target = self.canonical(target)

        if any(
            pattern.search(candidate) and not pattern.search(target)
            for pattern in self.excluded
        ):
            return False

        target_has_category = any(
            p.search(target) for p in self.category_terms
        )

        candidate_has_category = any(
            p.search(candidate) for p in self.category_terms
        )

        if target_has_category and not candidate_has_category:
            return False

        return True

    def equivalent(self, a, b):
        if not self.compatible(a, b):
            return False

        ha, hb = self.head_term(a), self.head_term(b)

        return (
            ha == hb
            or set(ha.split()) == set(hb.split())
            or self.similarity(a, b)
            >= self.c["matching"]["deduplication_threshold"]
        )

    def generate_heads(self, question):
        head = self.head_term(question)
        candidates = [head]

        intents, brands, _, _ = self.extract_intent(question)

        if "comparison" in intents and len(brands) == 2:
            a, b = sorted(brands)
            candidates.extend([f"{a} vs {b}", f"{b} vs {a}"])

        if head.endswith(" in india"):
            candidates.append(head[:-9].strip())

        output = []

        for candidate in candidates:
            if not candidate or not self.compatible(candidate, question):
                continue

            if not any(
                self.equivalent(candidate, previous)
                for previous in output
            ):
                output.append(candidate)

        return output[:self.c["max_variants"]] or [head]

    def create_clusters(self, questions):
        for question in questions:
            existing = next(
                (
                    cluster for cluster in self.clusters
                    if self.equivalent(
                        question, cluster["representative"]
                    )
                ),
                None
            )

            if existing is not None:
                existing["questions"].append(question)
                continue

            intents, brands, numbers, priority = (
                self.extract_intent(question)
            )

            self.clusters.append({
                "id": f"I{len(self.clusters) + 1:03d}",
                "representative": question,
                "questions": [question],
                "intents": sorted(intents),
                "brands": sorted(brands),
                "numbers": sorted(numbers),
                "priority": priority,
                "variants": self.generate_heads(question),
                "autocomplete_success": 0,
                "autocomplete_attempts": 0
            })

    def assign_keyword(self, keyword):
        candidates = []

        for i, cluster in enumerate(self.clusters):
            if not self.compatible(
                keyword, cluster["representative"]
            ):
                continue

            score = max(
                self.similarity(keyword, variant)
                for variant in cluster["variants"]
            )

            if score < self.c["matching"]["minimum_score"]:
                continue

            specificity = (
                cluster["priority"],
                len(cluster["intents"]),
                len(cluster["brands"]),
                len(cluster["numbers"])
            )

            candidates.append((specificity, score, i))

        if not candidates:
            return None

        candidates.sort(reverse=True)

        if len(candidates) > 1:
            first, second = candidates[:2]

            if (
                first[0] == second[0]
                and first[1] - second[1]
                < self.c["matching"]["ambiguity_margin"]
            ):
                return None

        return candidates[0][2]

    def request_with_retry(self, operation, source):
        for attempt in range(self.c["max_retries"] + 1):
            try:
                return operation()

            except Exception as exc:
                response = getattr(exc, "response", None)
                status = (
                    response.status_code
                    if response is not None else None
                )

                message = str(exc)

                if (
                    status == 429
                    or "429" in message
                    or "too many requests" in message.lower()
                ):
                    setattr(self, f"{source}_blocked", True)

                    self.errors[source].append(
                        "Rate limited: remaining requests stopped"
                    )

                    raise

                if attempt == self.c["max_retries"]:
                    self.errors[source].append(message)
                    raise

                time.sleep(min(2 ** attempt, 4))

    @lru_cache(maxsize=4096)
    def autocomplete(self, query):
        if self.autocomplete_blocked:
            return None

        def operation():
            response = self.session.get(
                "https://suggestqueries.google.com/complete/search",
                params={
                    "client": "firefox",
                    "q": query,
                    "gl": self.c["country"].lower(),
                    "hl": self.c["language"]
                },
                timeout=self.c["request_timeout"]
            )

            response.raise_for_status()
            data = response.json()

            if not isinstance(data, list) or len(data) < 2:
                raise ValueError("Invalid autocomplete response")

            return data[1]

        try:
            return self.request_with_retry(
                operation, "autocomplete"
            )

        except Exception:
            return None

    def autocomplete_scores(self):
        n = len(self.clusters)
        scores = np.zeros(n)
        coverage = np.zeros(n)
        discovered = defaultdict(set)

        for i, cluster in enumerate(self.clusters):
            head = cluster["variants"][0]

            prefixes = list(dict.fromkeys([
                head,
                " ".join(head.split()[:-1]),
                head + " "
            ]))

            prefixes = [p for p in prefixes if p.strip()]
            cluster["autocomplete_attempts"] = len(prefixes)

            for prefix in prefixes:
                if self.autocomplete_blocked:
                    break

                suggestions = self.autocomplete(prefix)

                if suggestions is None:
                    continue

                cluster["autocomplete_success"] += 1
                matched = False

                for suggestion in suggestions:
                    keyword = self.head_term(suggestion)
                    owner = self.assign_keyword(keyword)

                    if owner == i:
                        discovered[i].add(keyword)
                        matched = True
                    elif owner is None:
                        self.rejected_terms.add(keyword)

                scores[i] += int(matched)

            success = cluster["autocomplete_success"]

            if success:
                scores[i] /= success
                coverage[i] = success / len(prefixes)

        for i, variants in discovered.items():
            cluster = self.clusters[i]

            ranked = sorted(
                variants,
                key=lambda term: (
                    -self.similarity(
                        term, cluster["representative"]
                    ),
                    len(term),
                    term
                )
            )

            for term in ranked:
                if len(cluster["variants"]) >= self.c["max_variants"]:
                    break

                if not any(
                    self.equivalent(term, previous)
                    for previous in cluster["variants"]
                ):
                    cluster["variants"].append(term)

        self.register_source("autocomplete", scores, coverage)

    def trends_request(self, terms):
        if self.trends_blocked:
            return None

        terms = list(dict.fromkeys(terms))

        def operation():
            client = TrendReq(
                hl=self.c["language"],
                tz=-330,
                timeout=(5, self.c["request_timeout"])
            )

            client.build_payload(
                terms,
                timeframe=self.c["timeframe"],
                geo=self.c["country"]
            )

            data = client.interest_over_time()

            if data.empty:
                return {}

            if "isPartial" in data.columns:
                data = data.loc[~data["isPartial"].astype(bool)]

            return {
                term: float(data[term].mean())
                for term in terms
                if term in data.columns
                and not data[term].dropna().empty
            }

        try:
            result = self.request_with_retry(operation, "trends")
            time.sleep(self.c["request_delay"])
            return result

        except Exception:
            return None

    def trends_scores(self):
        n = len(self.clusters)
        scores = np.zeros(n)
        coverage = np.zeros(n)

        representatives = list(dict.fromkeys(
            cluster["variants"][0]
            for cluster in self.clusters
        ))

        anchor = None
        calibrated = {}

        for start in range(0, len(representatives), 5):
            values = self.trends_request(
                representatives[start:start + 5]
            )

            positive = {
                term: value
                for term, value in (values or {}).items()
                if np.isfinite(value) and value > 0
            }

            if positive:
                anchor = max(positive, key=positive.get)

                calibrated.update({
                    term: value / positive[anchor]
                    for term, value in positive.items()
                })

                break

            if self.trends_blocked:
                break

        if anchor is None:
            self.errors["trends"].append(
                "No measurable calibration anchor"
            )
            return

        terms = list(dict.fromkeys(
            variant
            for cluster in self.clusters
            for variant in cluster["variants"][:3]
            if variant not in calibrated
        ))

        for start in range(0, len(terms), 4):
            if self.trends_blocked:
                break

            values = self.trends_request(
                [anchor] + terms[start:start + 4]
            )

            if not values:
                continue

            anchor_value = values.get(anchor, 0)

            if anchor_value <= 0:
                self.errors["trends"].append(
                    "Anchor below measurable threshold"
                )
                continue

            for term, value in values.items():
                if np.isfinite(value) and value > 0:
                    calibrated[term] = value / anchor_value

        self.trends_terms = {
            term: {
                "calibrated_interest": calibrated.get(term),
                "cluster_index": self.assign_keyword(term),
                "status": (
                    "observed" if term in calibrated
                    else "unmeasurable_or_unavailable"
                )
            }
            for term in dict.fromkeys(
                variant
                for cluster in self.clusters
                for variant in cluster["variants"][:3]
            )
        }

        owned = defaultdict(list)

        for term, value in calibrated.items():
            owner = self.assign_keyword(term)

            if owner is not None:
                owned[owner].append(value)

        for i, cluster in enumerate(self.clusters):
            values = owned.get(i, [])

            if values:
                scores[i] = max(values)

                coverage[i] = min(
                    len(values) / min(len(cluster["variants"]), 3),
                    1.0
                )

        self.register_source("trends", scores, coverage)

    def keyword_scores(self, path):
        if not path:
            self.errors["keyword_volume"].append(
                "Optional CSV not supplied"
            )
            return

        try:
            data = pd.read_csv(path)

            if not {"keyword", "monthly_volume"}.issubset(data.columns):
                raise ValueError(
                    "CSV requires keyword and monthly_volume columns"
                )

            data["monthly_volume"] = pd.to_numeric(
                data["monthly_volume"]
                .astype(str)
                .str.replace(",", "", regex=False),
                errors="coerce"
            )

            data = data.dropna(
                subset=["keyword", "monthly_volume"]
            )

            data = data[
                np.isfinite(data["monthly_volume"])
                & (data["monthly_volume"] >= 0)
            ].copy()

            if "country" in data.columns:
                accepted = {self.c["country"].upper()}

                if self.c["country"].upper() == "IN":
                    accepted.add("INDIA")

                data = data[
                    data["country"].astype(str)
                    .str.strip().str.upper().isin(accepted)
                ]

            data["keyword"] = data["keyword"].map(self.canonical)

            data = data[data["keyword"] != ""].groupby(
                "keyword", as_index=False
            )["monthly_volume"].max()

            n = len(self.clusters)
            scores = np.zeros(n)
            coverage = np.zeros(n)
            assigned = defaultdict(list)
            unmatched = 0

            for row in data.itertuples(index=False):
                owner = self.assign_keyword(row.keyword)

                if owner is None:
                    unmatched += 1
                    continue

                assigned[owner].append(
                    (row.keyword, float(row.monthly_volume))
                )

            for i, entries in assigned.items():
                unique = []

                for keyword, volume in sorted(
                    entries, key=lambda x: -x[1]
                ):
                    if any(
                        self.equivalent(keyword, previous)
                        for previous, _ in unique
                    ):
                        continue

                    unique.append((keyword, volume))

                scores[i] = sum(volume for _, volume in unique)
                coverage[i] = min(len(unique) / 3, 1.0)

            self.keyword_details = {
                "matched": sum(map(len, assigned.values())),
                "unmatched_or_ambiguous": unmatched,
                "country_verified_from_csv": "country" in data.columns
            }

            self.register_source(
                "keyword_volume", scores, coverage
            )

        except Exception as exc:
            self.errors["keyword_volume"].append(str(exc))

    def register_source(self, name, scores, coverage):
        scores = np.asarray(scores, dtype=float)
        coverage = np.asarray(coverage, dtype=float)
        observed = coverage > 0

        if not observed.any() or scores[observed].sum() <= 0:
            self.errors[name].append("No positive measurable signal")
            return

        if len(scores) > 1 and observed.sum() < 2:
            self.errors[name].append(
                "Only one intent observed; insufficient comparison"
            )
            return

        if self.c["source_weights"].get(name, 0) <= 0:
            self.errors[name].append("Source disabled by weight")
            return

        self.sources[name] = {
            "scores": scores,
            "coverage": coverage
        }

    def source_distributions(self, sources=None):
        sources = self.sources if sources is None else sources
        output = {}

        for name, source in sources.items():
            values = source["scores"].astype(float).copy()
            observed = source["coverage"] > 0
            missing = ~observed

            if not observed.any() or values[observed].sum() <= 0:
                continue

            observed_mean = values[observed].mean()
            imputation_bounds = None

            if name == "trends" and missing.any():
                observed_shares = distribution(values[observed])

                lower = float(observed_shares.min())
                upper = float(np.median(observed_shares))
                midpoint = (lower + upper) / 2

                values[observed] = observed_shares
                values[missing] = midpoint

                imputation_bounds = {
                    "low": lower,
                    "mid": midpoint,
                    "high": upper,
                    "scale": "Observed-only normalized Trends shares before final normalization"
                }

            else:
                for i in np.flatnonzero(missing):
                    ratios = []

                    for other_name, other in sources.items():
                        if other_name == name:
                            continue

                        other_observed = other["coverage"] > 0
                        common = observed & other_observed

                        if not other_observed[i] or not common.any():
                            continue

                        reference = other["scores"][common].mean()

                        if reference > 0:
                            ratios.append(
                                other["scores"][i] / reference
                            )

                    values[i] = observed_mean * (
                        np.mean(ratios) if ratios else 1.0
                    )

            normalized = distribution(values)

            if normalized is not None:
                output[name] = {
                    "distribution": normalized,
                    "imputed": missing,
                    "completed_scores": values,
                    "imputation_bounds": imputation_bounds
                }

        return output

    def effective_weights(self, names, weights=None):
        weights = weights or self.c["source_weights"]
        total = sum(weights[name] for name in names)

        return {
            name: weights[name] / total
            for name in names
        } if total > 0 else {}

    def combine_sources(self, weights=None, sources=None):
        completed = self.source_distributions(sources)

        if not completed:
            return None

        effective = self.effective_weights(completed, weights)

        return sum(
            completed[name]["distribution"] * effective[name]
            for name in completed
        )

    def funnel_totals(self):
        return {
            scenario: float(np.prod([
                values[scenario]
                for values in self.c["funnel"].values()
            ]))
            for scenario in ["low", "mid", "high"]
        }

    def confidence(self, index):
        observed = [
            name for name, source in self.sources.items()
            if source["coverage"][index] > 0
        ]

        quantitative = [
            name for name in observed
            if name != "autocomplete"
        ]

        if not observed:
            return "Very Low - no direct evidence"

        if not quantitative:
            return "Very Low - assumption-driven"

        if len(quantitative) < 2:
            return "Low"

        shares = [
            self.source_distributions()[name]["distribution"][index]
            for name in quantitative
        ]

        disagreement = (
            max(shares) - min(shares)
        ) / max(np.mean(shares), 1e-9)

        coverage = np.mean([
            self.sources[name]["coverage"][index]
            for name in quantitative
        ])

        return (
            "Medium"
            if disagreement <= 0.5 and coverage >= 0.5
            else "Low"
        )

    def simulate(self, central):
        rng = np.random.default_rng(self.c["random_seed"])
        runs = self.c["simulation_runs"]
        n = len(self.clusters)

        completed = self.source_distributions()
        names = list(completed)

        weights = np.array([
            self.c["source_weights"][name]
            for name in names
        ])

        variation = self.c["weight_variation"]

        varied_weights = weights * rng.uniform(
            1 - variation,
            1 + variation,
            size=(runs, len(names))
        )

        varied_weights /= varied_weights.sum(
            axis=1, keepdims=True
        )

        source_samples = []
        imputation_percentiles = {}

        for name in names:
            source = self.sources[name]
            entry = completed[name]
            missing = entry["imputed"]
            bounds = entry["imputation_bounds"]

            sigma = (
                self.c["source_uncertainty"][name]
                / np.sqrt(np.maximum(source["coverage"], 0.25))
            )

            sigma[missing] = self.c["imputation_uncertainty"]

            if name == "trends" and bounds is not None:
                base = entry["completed_scores"]

                samples = np.tile(base, (runs, 1))

                observed = ~missing

                samples[:, observed] *= rng.lognormal(
                    0,
                    sigma[observed],
                    size=(runs, observed.sum())
                )

                draws = rng.uniform(
                    bounds["low"],
                    bounds["high"],
                    size=(runs, missing.sum())
                )

                samples[:, missing] = draws

                imputation_percentiles[name] = {
                    "bounds": bounds,
                    "cluster_ids": [
                        self.clusters[i]["id"]
                        for i in np.flatnonzero(missing)
                    ],
                    "pre_normalization_p10_p50_p90": (
                        np.quantile(
                            draws, [0.1, 0.5, 0.9], axis=0
                        ).T.tolist()
                    )
                }

            else:
                base = entry["distribution"]

                samples = np.maximum(base, 1e-9) * rng.lognormal(
                    0, sigma, size=(runs, n)
                )

            samples /= samples.sum(axis=1, keepdims=True)

            if name in imputation_percentiles:
                imputation_percentiles[name][
                    "normalized_p10_p50_p90"
                ] = np.quantile(
                    samples[:, missing],
                    [0.1, 0.5, 0.9],
                    axis=0
                ).T.tolist()

            source_samples.append(samples)

        source_samples = np.stack(source_samples, axis=1)

        simulated = (
            source_samples * varied_weights[:, :, None]
        ).sum(axis=1)

        funnel_samples = np.ones(runs)

        for stage in self.c["funnel"].values():
            low, mid, high = (
                stage["low"], stage["mid"], stage["high"]
            )

            samples = (
                np.full(runs, low)
                if low == high
                else rng.triangular(low, mid, high, runs)
            )

            funnel_samples *= samples

        monthly = simulated * funnel_samples[:, None]

        share_p10, share_p50, share_p90 = np.quantile(
            simulated, [0.1, 0.5, 0.9], axis=0
        )

        monthly_p10, monthly_p50, monthly_p90 = np.quantile(
            monthly, [0.1, 0.5, 0.9], axis=0
        )

        ranks = np.argsort(
            -simulated, axis=1, kind="stable"
        )

        central_ranks = np.argsort(
            -central, kind="stable"
        )

        stability = np.zeros(n)

        for rank, index in enumerate(central_ranks):
            stability[index] = np.mean(
                ranks[:, rank] == index
            )

        top_probability = np.bincount(
            ranks[:, 0], minlength=n
        ) / runs

        totals = self.funnel_totals()

        funnel_only = np.quantile(
            funnel_samples[:, None] * central,
            [0.1, 0.5, 0.9],
            axis=0
        )

        share_only = np.quantile(
            simulated * totals["mid"],
            [0.1, 0.5, 0.9],
            axis=0
        )

        return {
            "share_low": np.minimum(share_p10, central),
            "share_high": np.maximum(share_p90, central),
            "share_p10": share_p10,
            "share_p50": share_p50,
            "share_p90": share_p90,
            "monthly_low": monthly_p10,
            "monthly_mid": monthly_p50,
            "monthly_high": monthly_p90,
            "rank_stability": stability,
            "top_probability": top_probability,
            "funnel_percentiles": np.quantile(
                funnel_samples, [0.1, 0.5, 0.9]
            ),
            "funnel_only": funnel_only,
            "share_only": share_only,
            "outer_low": totals["low"] * simulated.min(axis=0),
            "outer_high": totals["high"] * simulated.max(axis=0),
            "imputation_percentiles": imputation_percentiles
        }

    def tie_groups(self, central, simulation):
        threshold = self.c["stability_threshold"]

        ordered = np.argsort(
            -central, kind="stable"
        ).tolist()

        low = simulation["share_p10"]
        high = simulation["share_p90"]
        stability = simulation["rank_stability"]

        def eligible(a, b):
            overlap = max(low[a], low[b]) <= min(high[a], high[b])

            unstable = (
                stability[a] < threshold
                or stability[b] < threshold
            )

            return overlap and unstable

        groups = []

        for index in ordered:
            if groups and all(
                eligible(index, member)
                for member in groups[-1]
            ):
                groups[-1].append(index)
            else:
                groups.append([index])

        result = {}
        rank = 1

        for group in groups:
            for index in group:
                result[index] = {
                    "rank": rank,
                    "tie": len(group) > 1,
                    "rank_label": (
                        f"{rank} (provisional tie)"
                        if len(group) > 1
                        else str(rank)
                    )
                }

            rank += len(group)

        return result

    def head_term_sensitivity(self, central):
        if "trends" not in self.sources:
            return []

        results = []

        for term, evidence in self.trends_terms.items():
            if evidence["calibrated_interest"] is None:
                continue

            owner = evidence["cluster_index"]

            if owner is None:
                continue

            alternative = {
                name: {
                    "scores": source["scores"].copy(),
                    "coverage": source["coverage"].copy()
                }
                for name, source in self.sources.items()
            }

            remaining = [
                item["calibrated_interest"]
                for other_term, item in self.trends_terms.items()
                if other_term != term
                and item["cluster_index"] == owner
                and item["calibrated_interest"] is not None
            ]

            alternative["trends"]["scores"][owner] = (
                max(remaining) if remaining else 0
            )

            alternative["trends"]["coverage"][owner] = (
                len(remaining)
                / min(len(self.clusters[owner]["variants"]), 3)
            )

            observed = alternative["trends"]["coverage"] > 0

            if (
                observed.sum() < min(2, len(self.clusters))
                or alternative["trends"]["scores"][observed].sum() <= 0
            ):
                alternative.pop("trends")

            revised = self.combine_sources(sources=alternative)

            if revised is None:
                continue

            results.append({
                "removed_term": term,
                "cluster_id": self.clusters[owner]["id"],
                "baseline_share_pct": round(central[owner] * 100, 2),
                "revised_share_pct": round(revised[owner] * 100, 2),
                "change_percentage_points": round(
                    (revised[owner] - central[owner]) * 100, 2
                )
            })

        return results

    def build_results(self, central, simulation=None):
        rows = []
        completed = self.source_distributions()

        ties = (
            self.tie_groups(central, simulation)
            if central is not None else {}
        )

        for i, cluster in enumerate(self.clusters):
            observed = [
                name for name, source in self.sources.items()
                if source["coverage"][i] > 0
            ]

            imputed = [
                name for name, source in completed.items()
                if source["imputed"][i]
            ]

            missing = [
                name for name in self.c["source_weights"]
                if name not in self.sources
            ]

            for question in cluster["questions"]:
                row = {
                    "question": question,
                    "cluster_id": cluster["id"],
                    "shared_intent": len(cluster["questions"]) > 1,
                    "intent": ", ".join(cluster["intents"]),
                    "sources_used": ", ".join(observed) or "None",
                    "imputed_sources": ", ".join(imputed) or "None",
                    "unavailable_sources": ", ".join(missing) or "None",
                    "trends_status": (
                        "Observed" if "trends" in observed
                        else "Imputed" if "trends" in imputed
                        else "Unavailable"
                    )
                }

                if central is None:
                    row.update({
                        "rank": None,
                        "rank_label": "Unavailable",
                        "relative_share_pct": None,
                        "demand_index": None,
                        "share_p10_pct": None,
                        "share_p50_pct": None,
                        "share_p90_pct": None,
                        "monthly_p10": None,
                        "monthly_p50": None,
                        "monthly_p90": None,
                        "monthly_low": None,
                        "monthly_mid": None,
                        "monthly_high": None,
                        "rank_stability_pct": None,
                        "top_rank_probability_pct": None,
                        "confidence": "Unavailable",
                        "estimate_type": "Insufficient evidence"
                    })

                else:
                    confidence = self.confidence(i)

                    p10 = int(round(simulation["monthly_low"][i]))
                    p50 = int(round(simulation["monthly_mid"][i]))
                    p90 = int(round(simulation["monthly_high"][i]))

                    row.update({
                        "rank": ties[i]["rank"],
                        "rank_label": ties[i]["rank_label"],
                        "relative_share_pct": round(central[i] * 100, 2),
                        "demand_index": round(
                            central[i] / central.max() * 100, 2
                        ),
                        "share_p10_pct": round(
                            simulation["share_p10"][i] * 100, 2
                        ),
                        "share_p50_pct": round(
                            simulation["share_p50"][i] * 100, 2
                        ),
                        "share_p90_pct": round(
                            simulation["share_p90"][i] * 100, 2
                        ),
                        "monthly_p10": p10,
                        "monthly_p50": p50,
                        "monthly_p90": p90,
                        "monthly_low": p10,
                        "monthly_mid": p50,
                        "monthly_high": p90,
                        "rank_stability_pct": round(
                            simulation["rank_stability"][i] * 100, 2
                        ),
                        "top_rank_probability_pct": round(
                            simulation["top_probability"][i] * 100, 2
                        ),
                        "confidence": confidence,
                        "estimate_type": (
                            "Assumption-driven, Very Low confidence"
                            if confidence.startswith("Very Low")
                            else "Proxy-based scenario estimate"
                        )
                    })

                rows.append(row)

        result = pd.DataFrame(rows)

        if central is not None:
            result = result.sort_values(
                ["rank", "relative_share_pct"],
                ascending=[True, False],
                kind="stable"
            )

        return result

    def estimate(self, questions, keyword_csv=None):
        self.create_clusters(questions)
        self.autocomplete_scores()
        self.trends_scores()
        self.keyword_scores(keyword_csv)

        central = self.combine_sources()

        if central is None:
            self.errors["estimation"].append(
                "No comparable demand evidence. "
                "Ranking and monthly estimates withheld."
            )

            return self.build_results(None)

        self.central = central
        self.simulation = self.simulate(central)
        self.sensitivity = self.head_term_sensitivity(central)

        return self.build_results(central, self.simulation)

    def report(self, results):
        completed = self.source_distributions()
        totals = self.funnel_totals()

        funnel_breakdown = {
            name: {
                "low": values["low"],
                "mid": values["mid"],
                "high": values["high"],
                "high_low_multiplier": (
                    values["high"] / values["low"]
                    if values["low"] > 0 else None
                )
            }
            for name, values in self.c["funnel"].items()
        }

        uncertainty = {}

        if hasattr(self, "simulation"):
            s = self.simulation

            uncertainty = {
                "funnel_p10_p50_p90": (
                    s["funnel_percentiles"].tolist()
                ),
                "funnel_only_p10_p50_p90": (
                    s["funnel_only"].T.tolist()
                ),
                "share_only_p10_p50_p90": (
                    s["share_only"].T.tolist()
                ),
                "trends_imputation_percentiles": s["imputation_percentiles"],
                "outer_scenario_low": s["outer_low"].tolist(),
                "outer_scenario_high": s["outer_high"].tolist(),
                "cluster_order": [
                    cluster["id"] for cluster in self.clusters
                ]
            }

        return {
            "country": self.c["country"],
            "category": self.c["category"],
            "timeframe": self.c["timeframe"],
            "matching_method": self.matching_method,
            "sources_used": list(self.sources),
            "source_errors": dict(self.errors),
            "source_references": self.c["source_references"],
            "configured_weights": self.c["source_weights"],
            "effective_global_weights": self.effective_weights(completed),
            "source_uncertainty": self.c["source_uncertainty"],
            "funnel_assumptions": self.c["funnel"],
            "funnel_totals": totals,
            "funnel_uncertainty_breakdown": funnel_breakdown,
            "uncertainty_analysis": uncertainty,
            "keyword_details": getattr(self, "keyword_details", {}),
            "intent_clusters": self.clusters,
            "rejected_terms": sorted(self.rejected_terms),
            "trends_term_evidence": self.trends_terms,
            "head_term_sensitivity": getattr(self, "sensitivity", []),
            "source_evidence": {
                name: {
                    "observed_scores": source["scores"].tolist(),
                    "coverage": source["coverage"].tolist(),
                    "completed_scores": (
                        completed[name]["completed_scores"].tolist()
                    ),
                    "normalized_distribution": (
                        completed[name]["distribution"].tolist()
                    ),
                    "imputed": completed[name]["imputed"].tolist(),
                    "imputation_bounds": completed[name]["imputation_bounds"]
                }
                for name, source in self.sources.items()
                if name in completed
            },
            "results": json.loads(
                results.to_json(orient="records")
            ),
            "limitations": [
                "Actual AI platform query volumes are unavailable.",
                "Search-to-AI demand transfer is an assumption.",
                "Autocomplete measures suggestion presence, not volume.",
                "Autocomplete-only estimates are assumption-driven.",
                "Google Trends zeros are treated as unmeasurable.",
                "All intents use the same globally normalized source weights.",
                "Missing source values are explicitly imputed, not observed.",
                "Missing Trends values are modeled between the lowest and median observed Trends shares before final normalization.",
                "Missing Trends uncertainty is propagated through simulated P10/P50/P90 estimates.",
                "Other missing proxy values use alternative proxy ratios or observed means.",
                "Trends uses maximum calibrated variant interest.",
                "Head-term sensitivity removes one measured variant at a time.",
                "Off-topic filtering depends on configured exclusion patterns.",
                "Duplicate questions share one estimate and must not be summed.",
                "Relative shares sum to 100 percent across unique clusters.",
                "P10/P50/P90 are simulated scenario percentiles, not validated confidence intervals.",
                "Funnel stages are assumed independent triangular distributions.",
                "Configured funnel midpoints are distribution modes, not medians.",
                "Individual monthly P50 estimates need not sum to the total funnel P50.",
                "Provisional ties indicate overlapping share ranges and unstable ranks.",
                "Every pair in a tie group has overlapping share ranges and at least one unstable rank; ties do not establish equal true demand.",
                "Ranking stability measures model sensitivity, not real-world probability.",
                "Google-derived sources are correlated proxies.",
                "Unique asker estimates assume one primary intent per person.",
                "Population overlap, weights and uncertainty parameters are assumptions.",
                "The 180M baseline is from CryptoRank reporting Sensor Tower data for January 2026; not independently verified.",
                "All-zero or incomparable evidence produces no ranking."
            ]
        }


def validate_config(config):
    required = {
        "monthly_ai_users",
        "category_shopping_share",
        "asking_ai_share",
        "intent_coverage"
    }

    if set(config["funnel"]) != required:
        raise ValueError("Invalid funnel stages")

    for name, values in config["funnel"].items():
        low, mid, high = [
            float(values[key])
            for key in ["low", "mid", "high"]
        ]

        if not all(np.isfinite([low, mid, high])):
            raise ValueError(f"Non-finite funnel values: {name}")

        if not 0 <= low <= mid <= high:
            raise ValueError(f"Invalid funnel range: {name}")

        if name != "monthly_ai_users" and high > 1:
            raise ValueError(f"Invalid proportion: {name}")

        if not values.get("source"):
            raise ValueError(f"Missing assumption source: {name}")

    weights = list(config["source_weights"].values())

    if any(not np.isfinite(v) or v < 0 for v in weights):
        raise ValueError("Invalid source weights")

    if sum(weights) <= 0:
        raise ValueError("At least one positive weight required")

    if config["max_variants"] < 1:
        raise ValueError("max_variants must be positive")

    if config["simulation_runs"] < 100:
        raise ValueError("At least 100 simulation runs required")

    if not 0 <= config["weight_variation"] < 1:
        raise ValueError("Invalid weight variation")

    if not 0 <= config["stability_threshold"] <= 1:
        raise ValueError("Invalid stability threshold")


def self_test(config):
    from copy import deepcopy
    from unittest.mock import Mock

    c = deepcopy(config)
    c["semantic_matching"]["enabled"] = False
    c["simulation_runs"] = 500

    estimator = DemandEstimator(c)

    estimator.create_clusters([
        "What is the quantum tunneling mechanism?"
    ])

    assert len(estimator.clusters) == 1
    assert estimator.clusters[0]["intents"] == ["custom"]
    assert estimator.clusters[0]["variants"]

    print("PASS: Unmatched custom intent")

    estimator = DemandEstimator(c)

    estimator.create_clusters([
        "Which is the best mattress in India?",
        "What is the best mattress in India?"
    ])

    assert len(estimator.clusters) == 1
    assert len(estimator.clusters[0]["questions"]) == 2

    print("PASS: Duplicate intent consolidation")

    estimator = DemandEstimator(c)

    estimator.create_clusters([
        "Which is the best mattress in India?",
        "Which mattress is good for back pain?",
        "Which mattress should I buy under ₹20,000?"
    ])

    assert estimator.assign_keyword(
        "best mattress for back pain"
    ) == 1

    assert estimator.assign_keyword(
        "best mattress under 20000"
    ) == 2

    print("PASS: Specific intent keyword assignment")

    assert estimator.assign_keyword(
        "mattress for back pain uk"
    ) is None

    assert estimator.assign_keyword(
        "best mattress in india reddit"
    ) is None

    assert estimator.assign_keyword(
        "bed under 20000"
    ) is None

    assert estimator.assign_keyword(
        "mattress in india"
    ) is None

    print("PASS: Off-topic and intent-drift filtering")

    estimator = DemandEstimator(c)

    response = requests.Response()
    response.status_code = 429

    estimator.session.get = Mock(
        side_effect=requests.HTTPError(
            "429 Too Many Requests",
            response=response
        )
    )

    assert estimator.autocomplete("test") is None
    assert estimator.autocomplete_blocked
    assert estimator.autocomplete("another test") is None
    assert estimator.session.get.call_count == 1

    print("PASS: Autocomplete rate limiting")

    estimator = DemandEstimator(c)

    def blocked():
        raise requests.HTTPError(
            "429 Too Many Requests",
            response=response
        )

    try:
        estimator.request_with_retry(blocked, "trends")
    except requests.HTTPError:
        pass

    assert estimator.trends_blocked
    assert estimator.trends_request(["test"]) is None

    print("PASS: Google Trends rate limiting")

    estimator = DemandEstimator(c)

    estimator.create_clusters([
        "Which is the best mattress in India?",
        "Which mattress is good for back pain?"
    ])

    estimator.register_source(
        "autocomplete",
        np.array([0.8, 0.2]),
        np.array([1.0, 1.0])
    )

    central = estimator.combine_sources()
    simulation = estimator.simulate(central)

    assert np.isclose(central.sum(), 1)
    assert np.all(simulation["share_low"] < central)
    assert np.all(simulation["share_high"] > central)

    assert np.all(
        simulation["monthly_low"] <= simulation["monthly_mid"]
    )

    assert np.all(
        simulation["monthly_mid"] <= simulation["monthly_high"]
    )

    assert estimator.confidence(0).startswith("Very Low")

    print("PASS: Single-source uncertainty")

    estimator = DemandEstimator(c)

    estimator.create_clusters([
        "Which is the best mattress in India?",
        "Which mattress is good for back pain?"
    ])

    assert estimator.combine_sources() is None

    results = estimator.build_results(None)

    assert results["demand_index"].isna().all()
    assert results["monthly_mid"].isna().all()

    print("PASS: Complete source failure")

    estimator = DemandEstimator(c)

    estimator.create_clusters([
        "Which is the best mattress in India?",
        "Which mattress is good for back pain?",
        "Which mattress should I buy under ₹20,000?"
    ])

    estimator.register_source(
        "autocomplete",
        [1, 1, 0.5],
        [1, 1, 1]
    )

    estimator.register_source(
        "trends",
        [10, 2, 0],
        [1, 1, 0]
    )

    completed = estimator.source_distributions()

    assert completed["trends"]["imputed"][2]
    assert completed["trends"]["completed_scores"][2] > 0

    weights = estimator.effective_weights(completed)

    assert np.isclose(sum(weights.values()), 1)

    expected = sum(
        completed[name]["distribution"] * weights[name]
        for name in completed
    )

    central = estimator.combine_sources()

    assert np.allclose(central, expected)
    assert np.isclose(central.sum(), 1)

    results = estimator.build_results(
        central, estimator.simulate(central)
    )

    budget = results.loc[results["intent"] == "budget"].iloc[0]

    assert budget["trends_status"] == "Imputed"
    assert budget["confidence"].startswith("Very Low")

    print("PASS: Global weights and explicit imputation")

    central = np.array([0.4, 0.35, 0.25])

    simulated = {
        "share_p10": np.array([0.25, 0.2, 0.05]),
        "share_p90": np.array([0.6, 0.5, 0.15]),
        "rank_stability": np.array([0.7, 0.4, 0.8])
    }

    groups = estimator.tie_groups(central, simulated)

    assert groups[0]["rank"] == groups[1]["rank"]
    assert groups[0]["tie"]
    assert groups[1]["tie"]
    assert not groups[2]["tie"]

    print("PASS: Overlapping unstable ranks produce ties")

    simulation = estimator.simulate(
        estimator.combine_sources()
    )

    assert np.all(
        simulation["monthly_low"] <= simulation["monthly_mid"]
    )

    assert np.all(
        simulation["monthly_mid"] <= simulation["monthly_high"]
    )

    assert np.all(
        simulation["share_p10"] <= simulation["share_p50"]
    )

    assert np.all(
        simulation["share_p50"] <= simulation["share_p90"]
    )

    print("PASS: P10/P50/P90 ordering")

    estimator = DemandEstimator(c)

    estimator.create_clusters([
        "Which is the best mattress in India?",
        "Which mattress is good for back pain?",
        "Which mattress should I buy under ₹20,000?",
        "Is Wakefit better than Sleepwell?"
    ])

    estimator.register_source(
        "autocomplete",
        [1, 1, 0.5, 1],
        [1, 1, 1, 1]
    )

    estimator.register_source(
        "trends",
        [10, 2, 0, 0.1],
        [1, 1, 0, 1]
    )

    completed = estimator.source_distributions()
    entry = completed["trends"]
    bounds = entry["imputation_bounds"]

    observed_shares = distribution([10, 2, 0.1])

    assert entry["imputed"][2]
    assert np.isclose(bounds["low"], observed_shares.min())
    assert np.isclose(bounds["high"], np.median(observed_shares))

    assert np.isclose(
        entry["completed_scores"][2],
        (bounds["low"] + bounds["high"]) / 2
    )

    assert np.isclose(entry["distribution"].sum(), 1)

    central = estimator.combine_sources()
    simulation = estimator.simulate(central)

    imputation = simulation["imputation_percentiles"]["trends"]

    p10, p50, p90 = imputation[
        "pre_normalization_p10_p50_p90"
    ][0]

    assert bounds["low"] <= p10 <= p50 <= p90 <= bounds["high"]

    assert p10 < p90

    assert np.all(
        simulation["monthly_low"] <= simulation["monthly_mid"]
    )

    assert np.all(
        simulation["monthly_mid"] <= simulation["monthly_high"]
    )

    print("PASS: Bounded Trends imputation propagated into simulation")

    central = np.array([0.5, 0.3, 0.2])

    simulated = {
        "share_p10": np.array([0.40, 0.25, 0.10]),
        "share_p90": np.array([0.60, 0.45, 0.30]),
        "rank_stability": np.array([0.40, 0.40, 0.40])
    }

    groups = estimator.tie_groups(central, simulated)

    assert groups[0]["rank"] == groups[1]["rank"]
    assert groups[0]["rank"] != groups[2]["rank"]
    assert not groups[2]["tie"]

    print("PASS: Transitive tie chaining prevented")

    simulated = {
        "share_p10": np.array([0.20, 0.15, 0.10]),
        "share_p90": np.array([0.60, 0.50, 0.40]),
        "rank_stability": np.array([0.40, 0.40, 0.40])
    }

    groups = estimator.tie_groups(central, simulated)

    assert groups[0]["rank"] == groups[1]["rank"]
    assert groups[1]["rank"] == groups[2]["rank"]

    print("PASS: Genuine mutual overlaps retain ties")

    simulated["rank_stability"] = np.array([0.8, 0.8, 0.8])

    groups = estimator.tie_groups(central, simulated)

    assert not any(group["tie"] for group in groups.values())

    print("PASS: Stable overlapping ranks remain distinct")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--questions", default="questions.txt")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--keywords", default=None)
    parser.add_argument("--output", default="results.csv")
    parser.add_argument("--report", default="report.json")
    parser.add_argument("--self-test", action="store_true")

    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)

    validate_config(config)

    if args.self_test:
        self_test(config)
        return

    questions = load_questions(args.questions)

    if not questions:
        raise SystemExit("No questions supplied")

    estimator = DemandEstimator(config)
    results = estimator.estimate(questions, args.keywords)

    results.to_csv(
        args.output,
        index=False,
        encoding="utf-8-sig"
    )

    report = estimator.report(results)

    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    print("\nAI QUESTION DEMAND ESTIMATION")
    print("=" * 100)

    print(results[[
        "rank_label",
        "question",
        "relative_share_pct",
        "demand_index",
        "monthly_p10",
        "monthly_p50",
        "monthly_p90",
        "trends_status",
        "confidence"
    ]].to_string(index=False))

    print("\nSOURCES USED")
    print(", ".join(estimator.sources) or "None")

    print("\nGLOBAL SOURCE WEIGHTS")

    for name, weight in report["effective_global_weights"].items():
        print(f"{name}: {weight:.2%}")

    print("\nSOURCE LIMITATIONS")

    for name, errors in estimator.errors.items():
        for error in dict.fromkeys(errors):
            print(f"{name}: {error}")

    print("\nRANKING STABILITY")

    if results["demand_index"].notna().any():
        print(results[[
            "question",
            "rank_label",
            "rank_stability_pct",
            "top_rank_probability_pct",
            "imputed_sources"
        ]].to_string(index=False))

    else:
        print("Unavailable: insufficient comparable evidence")

    print("\nFUNNEL ASSUMPTIONS")

    for name, values in config["funnel"].items():
        print(
            f"{name}: "
            f"{values['low']} / "
            f"{values['mid']} / "
            f"{values['high']}"
        )
        print(f"  {values['source']}")

    uncertainty = report["uncertainty_analysis"]

    if uncertainty:
        print("\nTOTAL FUNNEL P10 / P50 / P90")

        print(" / ".join(
            f"{value:,.0f}"
            for value in uncertainty["funnel_p10_p50_p90"]
        ))

    print("\nHEAD-TERM SENSITIVITY")

    if report["head_term_sensitivity"]:
        print(pd.DataFrame(
            report["head_term_sensitivity"]
        ).to_string(index=False))

    else:
        print("Unavailable")

    print("\nMATCHING METHOD")
    print(estimator.matching_method)

    print("\nP10/P50/P90 are assumption-based scenario percentiles.")
    print("Imputed values are not observed search demand.")
    print("Provisional ties do not establish equal actual demand.")
    print("Duplicate intent rows must not be added together.")

    print(f"\nResults saved to {args.output}")
    print(f"Report saved to {args.report}")


if __name__ == "__main__":
    main()