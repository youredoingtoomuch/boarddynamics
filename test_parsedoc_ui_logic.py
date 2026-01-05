import json
import shutil
import subprocess
from pathlib import Path

import pytest


SKIP_NODE = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime is required for UI script checks"
)


def _extract_js_function(source: str, name: str, next_name: str) -> str:
    start_token = f"function {name}"
    end_token = f"function {next_name}"

    try:
        start_idx = source.index(start_token)
        end_idx = source.index(end_token, start_idx)
    except ValueError as err:  # pragma: no cover - defensive guard
        raise ValueError(f"Unable to extract function {name}") from err

    return source[start_idx:end_idx].replace("{{", "{").replace("}}", "}").rstrip()


def _run_node(script: str) -> str:
    result = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _extract_js_function_block(source: str, name: str) -> str:
    start_token = f"async function {name}"

    try:
        start_idx = source.index(start_token)
    except ValueError:
        start_token = f"function {name}"
        try:
            start_idx = source.index(start_token)
        except ValueError as err:  # pragma: no cover - defensive guard
            raise ValueError(f"Unable to locate function {name}") from err

    brace_idx = source.index("{", start_idx)

    depth = 0
    end_idx = None
    for idx in range(brace_idx, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = idx + 1
                break

    if end_idx is None:  # pragma: no cover - defensive guard
        raise ValueError(f"Unable to find end of function {name}")

    return source[start_idx:end_idx].replace("{{", "{").replace("}}", "}").rstrip()


def test_topic_assessment_omits_holistic_response():
    from parsedoc import _render_topic_assessment

    assessment = {
        "response": "Topic-specific summary",
        "holistic_response": "Holistic context that should be hidden",
        "passages": [{"index": 0, "text": "Primary passage"}],
    }

    html = _render_topic_assessment(assessment)

    assert "Topic-specific summary" in html
    assert "Holistic context that should be hidden" not in html
    assert "Primary passage" in html


@SKIP_NODE
def test_template_application_skips_agenda_blocks():
    source = Path("parsedoc.py").read_text()

    dot_product = _extract_js_function(source, "dotProduct", "cosineDistance")
    cosine_distance = _extract_js_function(source, "cosineDistance", "normalizeVector")
    normalize_vector = _extract_js_function(source, "normalizeVector", "computeMeans")
    get_vector_with_segment = _extract_js_function(source, "getVectorWithSegment", "getBaseVector")
    smart_select_from_vector = _extract_js_function(source, "smartSelectFromVector", "applyTemplateVectors")
    apply_template_vectors = _extract_js_function(source, "applyTemplateVectors", "applyTemplateIfAvailable")
    apply_minutes = _extract_js_function(source, "applyMinutes", "findSimilarIndices")

    script = f"""
    const agendaState = [false, true, false];
    const minuteState = [false, false, false];
    const agendaSegments = [0, 0, 0];
    const embeddings = [
        [1, 0],
        [1, 0],
        [0, 1],
    ];
    const totalItems = embeddings.length;
    const selectionStage = 'minutes';
    let activeTemplate = {{ minutes: {{ selected: [[1, 0]], deselected: [] }} }};
    let templateApplied = {{ agenda: false, minutes: false }};
    const templateApplicationLog = {{
        agenda: {{ selected: new Set(), deselected: new Set() }},
        minutes: {{ selected: new Set(), deselected: new Set() }},
    }};
    const templateDebugEnabled = false;
    const manualCache = {{ selected: {{}}, deselected: {{}} }};

    function recordManualCache() {{}}
    function resetTemplateImprintStage() {{}}
    function recomputeAgendaSegments() {{}}
    function refreshBlockClasses() {{}}
    function applyAgenda() {{ return []; }}
    function updateMinuteClass() {{}}
    const document = {{ querySelector: () => null }};

    {dot_product}
    {cosine_distance}
    {normalize_vector}
    {get_vector_with_segment}
    {smart_select_from_vector}
    {apply_minutes}
    {apply_template_vectors}

    applyTemplateVectors('minutes');
    console.log(JSON.stringify(minuteState));
    """

    minutes_state = json.loads(_run_node(script))
    assert minutes_state[1] is False
    assert minutes_state.count(True) >= 1


@SKIP_NODE
def test_far_deselection_does_not_override_near_selection():
    source = Path("parsedoc.py").read_text()

    dot_product = _extract_js_function(source, "dotProduct", "cosineDistance")
    cosine_distance = _extract_js_function(source, "cosineDistance", "normalizeVector")
    normalize_vector = _extract_js_function(source, "normalizeVector", "computeMeans")
    get_vector_with_segment = _extract_js_function(source, "getVectorWithSegment", "getBaseVector")
    smart_select_from_vector = _extract_js_function(source, "smartSelectFromVector", "applyTemplateVectors")
    apply_template_vectors = _extract_js_function(source, "applyTemplateVectors", "applyTemplateIfAvailable")
    apply_minutes = _extract_js_function(source, "applyMinutes", "findSimilarIndices")

    script = f"""
    const agendaState = [false, false, false];
    const minuteState = [false, false, false];
    const agendaSegments = [0, 0, 0];
    const embeddings = [
        [1, 0],
        [0.5, Math.sqrt(3) / 2],
        [-1, 0],
    ];
    const totalItems = embeddings.length;
    const selectionStage = 'minutes';
    let activeTemplate = {{ minutes: {{ selected: [[0.5, Math.sqrt(3) / 2]], deselected: [[1, 0]] }} }};
    let templateApplied = {{ agenda: false, minutes: false }};
    const templateApplicationLog = {{
        agenda: {{ selected: new Set(), deselected: new Set() }},
        minutes: {{ selected: new Set(), deselected: new Set() }},
    }};
    const templateDebugEnabled = false;
    const manualCache = {{ selected: {{}}, deselected: {{}} }};

    function recordManualCache() {{}}
    function resetTemplateImprintStage() {{}}
    function recomputeAgendaSegments() {{}}
    function refreshBlockClasses() {{}}
    function applyAgenda() {{ return []; }}
    function updateMinuteClass() {{}}
    const document = {{ querySelector: () => null }};

    {dot_product}
    {cosine_distance}
    {normalize_vector}
    {get_vector_with_segment}
    {smart_select_from_vector}
    {apply_minutes}
    {apply_template_vectors}

    applyTemplateVectors('minutes');
    console.log(JSON.stringify(minuteState));
    """

    minutes_state = json.loads(_run_node(script))
    assert minutes_state == [False, True, False]


@SKIP_NODE
def test_manual_choice_blocks_later_template_deselection():
    source = Path("parsedoc.py").read_text()

    dot_product = _extract_js_function(source, "dotProduct", "cosineDistance")
    cosine_distance = _extract_js_function(source, "cosineDistance", "normalizeVector")
    normalize_vector = _extract_js_function(source, "normalizeVector", "computeMeans")
    get_vector_with_segment = _extract_js_function(source, "getVectorWithSegment", "getBaseVector")
    smart_select_from_vector = _extract_js_function(source, "smartSelectFromVector", "applyTemplateVectors")
    apply_template_vectors = _extract_js_function(source, "applyTemplateVectors", "applyTemplateIfAvailable")
    apply_minutes = _extract_js_function(source, "applyMinutes", "findSimilarIndices")

    script = f"""
    const agendaState = [false, false];
    const minuteState = [false, false];
    const agendaSegments = [0, 0];
    const embeddings = [
        [1, 0],
        [0, 1],
    ];
    const totalItems = embeddings.length;
    const selectionStage = 'minutes';
    let activeTemplate = {{ minutes: {{ selected: [], deselected: [[0, 1]] }} }};
    let templateApplied = {{ agenda: false, minutes: false }};
    const templateApplicationLog = {{
        agenda: {{ selected: new Set(), deselected: new Set() }},
        minutes: {{ selected: new Set(), deselected: new Set() }},
    }};
    const templateDebugEnabled = false;
    const manualCache = {{ selected: {{ 1: {{ vector: [0, 1], preview: 'manual', sourceIndex: 1 }} }}, deselected: {{}} }};

    function recordManualCache() {{}}
    function resetTemplateImprintStage() {{}}
    function recomputeAgendaSegments() {{}}
    function refreshBlockClasses() {{}}
    function applyAgenda() {{ return []; }}
    function updateMinuteClass() {{}}
    const document = {{ querySelector: () => null }};

    {dot_product}
    {cosine_distance}
    {normalize_vector}
    {get_vector_with_segment}
    {smart_select_from_vector}
    {apply_minutes}
    {apply_template_vectors}

    applyTemplateVectors('minutes');
    console.log(JSON.stringify(minuteState));
    """

    minutes_state = json.loads(_run_node(script))
    assert minutes_state == [False, True]


@SKIP_NODE
def test_apply_minutes_ignores_agenda_indices():
    source = Path("parsedoc.py").read_text()
    apply_minutes = _extract_js_function(source, "applyMinutes", "findSimilarIndices")

    script = f"""
    const agendaState = [false, true];
    const minuteState = [false, false];
    function updateMinuteClass() {{}}
    const document = {{ querySelector: () => null }};

    {apply_minutes}

    const changes = applyMinutes([0, 1], true);
    console.log(JSON.stringify({{ minuteState, changes }}));
    """

    result = _run_node(script)
    assert result == '{"minuteState":[true,false],"changes":[0]}'


@SKIP_NODE
def test_smart_select_toggle_stays_enabled_across_stages():
    source = Path("parsedoc.py").read_text()
    lock_agenda_selection = _extract_js_function_block(source, "lockAgendaSelection")
    finalize_minutes_selection = _extract_js_function_block(source, "finalizeMinutesSelection")

    script = f"""
    let agendaLocked = false;
    let minuteLocked = false;
    let selectionStage = 'agenda';
    let smartSelectEnabled = true;

    const toggleButton = {{ disabled: false, textContent: '' }};
    const confirmButton = {{ disabled: true, textContent: '' }};

    function persistSmartSelectPreference() {{}}
    function snapshotHistory() {{}}
    function seedManualCacheFromTemplate() {{}}
    function applyTemplateIfAvailable() {{}}
    function updateToggleLabel() {{ toggleButton.labelUpdated = true; }}
    function refreshBlockClasses() {{}}
    function emitEventToBackend() {{}}
    function renderMinutesView() {{}}
    async function maybeSaveTemplate() {{}}
    async function advanceQueueIfAvailable() {{}}

    {lock_agenda_selection}
    {finalize_minutes_selection}

    lockAgendaSelection();
    const afterAgendaDisabled = toggleButton.disabled;

    finalizeMinutesSelection().then(() => {{
        console.log(JSON.stringify({{
            afterAgendaDisabled,
            afterMinutesDisabled: toggleButton.disabled,
            selectionStage,
            minuteLocked,
        }}));
    }});
    """

    result = json.loads(_run_node(script))
    assert result["afterAgendaDisabled"] is False
    assert result["afterMinutesDisabled"] is False
