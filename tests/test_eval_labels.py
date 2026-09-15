from patchwork.eval.labels import derive_component


def test_prefix_conventions_normalize_to_one_component():
    assert derive_component(["bug", "area/upload"]) == "upload"
    assert derive_component(["component: API"]) == "api"
    assert derive_component(["pkg/runtime"]) == "runtime"


def test_explicit_map_beats_the_heuristic():
    assert derive_component(["area/upload"], {"area/upload": "transfer"}) == "transfer"


def test_process_labels_are_not_components():
    assert derive_component(["bug", "P1", "needs-triage", "stale"]) is None


def test_a_single_bare_label_is_taken_as_the_component():
    assert derive_component(["bug", "networking"]) == "networking"


def test_two_bare_labels_are_ambiguous_and_left_unlabelled():
    # Guessing here would silently corrupt the routing target.
    assert derive_component(["networking", "storage"]) is None


def test_two_area_labels_resolve_deterministically():
    first = derive_component(["area/upload", "area/api"])
    second = derive_component(["area/api", "area/upload"])
    assert first == second == "api"


# Regressions found by mining pydantic/pydantic, whose labels are "bug V2", "pending",
# "deferred" and "topic-pep747".


def test_a_versioned_process_label_is_not_a_component():
    # The old heuristic saw one bare label and confidently answered "bug-v2".
    assert derive_component(["bug V2"]) is None
    assert derive_component(["bug V2", "pending"]) is None
    assert derive_component(["feature request", "deferred"]) is None


def test_hyphenated_prefixes_are_recognized_like_their_colon_forms():
    assert derive_component(["topic-pep747"]) == "pep747"
    assert derive_component(["area-networking"]) == "networking"


def test_a_component_label_still_wins_alongside_process_labels():
    assert derive_component(["bug V2", "pending", "topic-pep747"]) == "pep747"
