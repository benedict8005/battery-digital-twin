"""The GitHub issue forms under ``.github/ISSUE_TEMPLATE`` are well formed.

GitHub only reports a broken issue form when someone opens the "New issue" page, so these
checks catch the usual mistakes (a missing key, a duplicate field id, an unknown field type)
before a change is merged. They need PyYAML and skip without it.
"""

import pathlib

import pytest

yaml = pytest.importorskip("yaml")

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEMPLATE_DIR = ROOT / ".github" / "ISSUE_TEMPLATE"
FORMS = sorted(p for p in TEMPLATE_DIR.glob("*.yml") if p.name != "config.yml")

# Field types GitHub's issue forms accept.
FIELD_TYPES = {"markdown", "textarea", "input", "dropdown", "checkboxes"}


def _load(path):
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_expected_forms_exist():
    assert [p.name for p in FORMS] == ["bug_report.yml", "feature_request.yml"]


@pytest.mark.parametrize("path", FORMS, ids=lambda p: p.name)
def test_form_has_name_description_and_body(path):
    form = _load(path)
    assert isinstance(form, dict)
    assert isinstance(form.get("name"), str) and form["name"].strip()
    assert isinstance(form.get("description"), str) and form["description"].strip()
    assert isinstance(form.get("body"), list) and form["body"]


@pytest.mark.parametrize("path", FORMS, ids=lambda p: p.name)
def test_form_fields_are_valid(path):
    body = _load(path)["body"]
    ids = []
    for index, field in enumerate(body):
        where = f"{path.name}, body item {index}"
        assert field.get("type") in FIELD_TYPES, f"{where}: unknown type {field.get('type')!r}"
        attributes = field.get("attributes")
        assert isinstance(attributes, dict), f"{where}: missing attributes"
        if field["type"] == "markdown":
            assert attributes.get("value", "").strip(), f"{where}: empty markdown"
            continue
        assert attributes.get("label", "").strip(), f"{where}: missing label"
        assert field.get("id"), f"{where}: input fields need an id"
        ids.append(field["id"])
        required = field.get("validations", {}).get("required", False)
        assert isinstance(required, bool), f"{where}: validations.required must be true or false"
    assert len(ids) == len(set(ids)), f"{path.name}: duplicate field ids {ids}"
    assert any(f.get("validations", {}).get("required") for f in body), f"{path.name}: no required field"


@pytest.mark.parametrize("path", FORMS, ids=lambda p: p.name)
def test_form_labels_are_strings(path):
    labels = _load(path).get("labels", [])
    assert isinstance(labels, list)
    assert all(isinstance(label, str) and label for label in labels)


def test_bug_report_asks_for_command_output_and_versions():
    ids = {field.get("id") for field in _load(TEMPLATE_DIR / "bug_report.yml")["body"]}
    assert {"command", "output", "version", "environment"} <= ids


def test_chooser_config_links_are_https():
    config = _load(TEMPLATE_DIR / "config.yml")
    assert isinstance(config.get("blank_issues_enabled"), bool)
    for link in config.get("contact_links", []):
        assert link["name"].strip() and link["about"].strip()
        assert link["url"].startswith("https://github.com/benedict8005/battery-digital-twin/")


def test_chooser_config_links_point_at_real_files():
    prefix = "https://github.com/benedict8005/battery-digital-twin/blob/main/"
    for link in _load(TEMPLATE_DIR / "config.yml").get("contact_links", []):
        if link["url"].startswith(prefix):
            assert (ROOT / link["url"][len(prefix) :]).is_file(), link["url"]
