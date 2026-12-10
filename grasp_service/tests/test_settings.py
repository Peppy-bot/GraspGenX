"""The settings: defaults, flags against variables, and each refusal."""

from pathlib import Path

import pytest

from grasp_service.settings import (
    OPTIONS,
    REQUIRED,
    Settings,
    SettingsError,
    parse_settings,
)

README = Path(__file__).resolve().parents[1] / "README.md"


def readme_defaults() -> dict[str, str]:
    """The default of each variable in the settings table of the README."""
    defaults = {}
    for line in README.read_text().splitlines():
        cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        if len(cells) == 4 and cells[2].startswith("GRASP_SERVICE_"):
            defaults[cells[2]] = cells[3]
    return defaults


def shown(default) -> str:
    """A default as the README gives it."""
    if default is REQUIRED:
        return "required"
    if default is None:
        return "not set"
    if isinstance(default, tuple):
        return ",".join(default)
    if isinstance(default, float) and default.is_integer():
        return str(int(default))
    return str(default)


@pytest.fixture
def folders(tmp_path):
    """A checkpoint root and an assets folder that exist."""
    (tmp_path / "release").mkdir()
    (tmp_path / "assets").mkdir()
    return {
        "GRASP_SERVICE_CONFIG": str(tmp_path / "release"),
        "GRASP_SERVICE_ASSETS_DIR": str(tmp_path / "assets"),
    }


def test_the_defaults_are_those_of_the_readme(folders):
    settings = parse_settings([], folders)
    assert settings == Settings(
        config=settings.config,
        assets_dir=settings.assets_dir,
        grippers=("openarm_v2",),
        host="0.0.0.0",
        port=8600,
        api_token=None,
        num_grasps=200,
        max_queue=4,
        queue_timeout_s=10.0,
        max_points=20000,
        max_body_bytes=1048576,
    )
    assert str(settings.config) == folders["GRASP_SERVICE_CONFIG"]
    assert str(settings.assets_dir) == folders["GRASP_SERVICE_ASSETS_DIR"]
    assert readme_defaults() == {
        option.variable: shown(option.default) for option in OPTIONS
    }


def test_a_flag_wins_over_its_environment_variable(folders, tmp_path):
    (tmp_path / "other").mkdir()
    environ = {
        **folders,
        "GRASP_SERVICE_PORT": "9000",
        "GRASP_SERVICE_MAX_QUEUE": "7",
        "GRASP_SERVICE_GRIPPERS": "from_the_environment",
    }
    flags = ["--port", "9100", "--grippers", "from_the_flag"]
    settings = parse_settings([*flags, "--config", str(tmp_path / "other")], environ)
    assert settings.port == 9100
    assert settings.grippers == ("from_the_flag",)
    assert settings.config == tmp_path / "other"
    assert settings.max_queue == 7  # no flag: the variable gives it


def test_the_token_comes_from_the_environment_only(folders, capsys):
    settings = parse_settings([], {**folders, "GRASP_SERVICE_API_TOKEN": "abc.123"})
    assert settings.api_token == "abc.123"
    with pytest.raises(SystemExit):
        parse_settings(["--api-token", "abc.123"], folders)
    capsys.readouterr()


@pytest.mark.parametrize("token", ["", "café", "two words", "tab\there"])
def test_a_token_that_is_set_but_empty_or_not_ascii_refuses_the_start(folders, token):
    with pytest.raises(SettingsError, match="^GRASP_SERVICE_API_TOKEN: ") as refusal:
        parse_settings([], {**folders, "GRASP_SERVICE_API_TOKEN": token})
    if token:
        assert token not in str(refusal.value)


@pytest.mark.parametrize(
    "variable, flag, value",
    [
        ("GRASP_SERVICE_PORT", "--port", "0"),
        ("GRASP_SERVICE_PORT", "--port", "65536"),
        ("GRASP_SERVICE_PORT", "--port", "http"),
        ("GRASP_SERVICE_NUM_GRASPS", "--num-grasps", "0"),
        ("GRASP_SERVICE_MAX_QUEUE", "--max-queue", "-1"),
        ("GRASP_SERVICE_QUEUE_TIMEOUT_S", "--queue-timeout-s", "0"),
        ("GRASP_SERVICE_QUEUE_TIMEOUT_S", "--queue-timeout-s", "nan"),
        ("GRASP_SERVICE_QUEUE_TIMEOUT_S", "--queue-timeout-s", "inf"),
        ("GRASP_SERVICE_MAX_POINTS", "--max-points", "99"),
        ("GRASP_SERVICE_MAX_BODY_BYTES", "--max-body-bytes", "0"),
        ("GRASP_SERVICE_GRIPPERS", "--grippers", " , "),
        ("GRASP_SERVICE_CONFIG", "--config", "/no/such/folder"),
    ],
)
def test_a_value_out_of_range_refuses_the_start(folders, variable, flag, value):
    with pytest.raises(SettingsError, match=f"^{variable}: "):
        parse_settings([], {**folders, variable: value})
    with pytest.raises(SettingsError, match=f"^{flag}: "):
        parse_settings([flag, value], folders)


def test_the_gripper_list_is_split_on_commas_with_no_duplicate(folders):
    settings = parse_settings(
        ["--grippers", " openarm_v2, other ,openarm_v2,,third"], folders
    )
    assert settings.grippers == ("openarm_v2", "other", "third")


@pytest.mark.parametrize(
    "missing, words",
    [
        ("GRASP_SERVICE_CONFIG", "--config"),
        ("GRASP_SERVICE_ASSETS_DIR", "--assets-dir"),
    ],
)
def test_the_checkpoint_root_and_the_assets_folder_are_required(
    folders, missing, words
):
    environ = {k: v for k, v in folders.items() if k != missing}
    with pytest.raises(SettingsError, match=f"^{words} \\(or {missing}\\) is required"):
        parse_settings([], environ)
