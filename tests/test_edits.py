from voice.trainer.edits import save_edit_pairs


def test_save_edit_pairs(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_HOME", str(tmp_path))
    from voice.config import get_settings

    get_settings.cache_clear()
    from voice.store import PersonStore

    original = "# Title\n\nFirst paragraph stays the same.\n\nSecond paragraph, as the tool wrote it."
    edited = "# Title\n\nFirst paragraph stays the same.\n\nSecond paragraph - the way I'd actually put it."
    assert save_edit_pairs("me", original, edited) == 1
    pairs = PersonStore("me").load_pairs()
    assert pairs[0].neutral.startswith("Second paragraph, as") and pairs[0].prompt_type == "edit"
    get_settings.cache_clear()
