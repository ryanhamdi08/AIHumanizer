"""Command-line interface: `voice ingest`, `voice profile`, `voice index`, `voice rewrite`, `voice inspect`."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="Rewrite text in a specific person's voice.")


@app.command()
def ingest(
    person: str = typer.Argument(..., help="Short id for the person, e.g. 'me'."),
    paths: list[Path] = typer.Argument(..., help="Files or folders (.docx, .md, .txt, .pdf)."),
    genre: str = typer.Option("other", help="essay | article | report | blog | academic | other"),
):
    """Import writing into a person's store."""
    from voice.ingest.clean import dedupe, mark_spans
    from voice.ingest.loaders import load_path
    from voice.store import PersonStore

    docs = []
    for p in paths:
        try:
            loaded = load_path(p)
        except ValueError as e:
            typer.secho(f"skip {p}: {e}", fg="yellow")
            continue
        docs.extend(mark_spans(d.model_copy(update={"genre": genre})) for d in loaded)
    docs = [d for d in docs if d.n_words >= 50]
    store = PersonStore(person)
    all_docs = store.add_documents(docs)
    kept, dropped = dedupe(all_docs)
    if dropped:
        store.save_documents(kept)
        typer.echo(f"Dropped {len(dropped)} near-duplicate document(s) (older drafts).")
    words = sum(d.n_words for d in kept)
    typer.echo(f"Imported {len(docs)} document(s). '{person}' now has {len(kept)} documents, {words:,} words.")
    typer.echo(f"Next: voice profile {person}")


@app.command()
def profile(
    person: str,
    show: bool = typer.Option(True, help="Print the profile sheet."),
    holdout: bool = typer.Option(None, help="Hold out recent documents for evaluation. "
                                 "--no-holdout uses everything for the profile. "
                                 "Default: the choice from your last run (hold out if never set)."),
):
    """Split off held-out documents, build the style profile and retrieval chunks."""
    from voice.profile.build import render_profile_sheet
    from voice.profile.rebuild import rebuild

    try:
        r = rebuild(person, holdout=holdout)
    except ValueError as e:
        raise typer.Exit(str(e)) from e
    prof = r.profile
    typer.echo(
        f"Profile: {prof.n_words:,} words from {r.n_profile_docs} docs (tier {prof.tier}); "
        f"{r.n_holdout} docs held out for evaluation; {r.n_chunks} retrieval chunks."
    )
    if prof.tier == "S":
        typer.secho("Small corpus: rewrites will be less faithful. More writing helps.", fg="yellow")
    if show:
        typer.echo("\n" + render_profile_sheet(prof))
    typer.echo(f"\nNext: voice index {person}")


@app.command()
def index(person: str):
    """Embed retrieval chunks and build the sentence bank for collage mode. Downloads models on first run."""
    from voice.collage.bank import build_bank
    from voice.retrieve.index import build_index
    from voice.store import PersonStore

    n = build_index(person)
    store = PersonStore(person)
    hold = store.holdout_ids()
    nb = build_bank(person, [d for d in store.load_documents() if d.id not in hold])
    typer.echo(f"Indexed {n} chunks and {nb} sentences for '{person}'.")


@app.command()
def inspect(person: str):
    """Show the profile sheet and store summary."""
    from voice.profile.build import render_profile_sheet
    from voice.store import PersonStore

    store = PersonStore(person)
    prof = store.load_profile()
    typer.echo(f"Store: {store.dir}")
    typer.echo(f"Parallel pairs (edits/trainer): {len(store.load_pairs())}")
    typer.echo("\n" + render_profile_sheet(prof))


@app.command()
def rewrite(
    person: str,
    input_path: Path = typer.Argument(..., help="Text to rewrite (.md, .txt, .docx, .pdf)."),
    out: Path = typer.Option(None, "--out", "-o", help="Write the result here (default: print)."),
    n: int = typer.Option(None, help="Candidates per paragraph or section (default from settings)."),
    mode: str = typer.Option(None, help="para | doc | both | collage (default from settings, VOICE_MODE)."),
    diagnostics: bool = typer.Option(True, help="Print per-paragraph scores and gaps."),
    sources: bool = typer.Option(False, "--sources", help="Collage mode: also write <out>.sources.md showing "
                                 "which of your sentences each output sentence came from."),
):
    """Rewrite a document in the person's voice."""
    from voice.generate.compose import rewrite_document
    from voice.ingest.loaders import load_path

    doc = load_path(input_path)[0]
    result = rewrite_document(person, doc, n_candidates=n, mode=mode)
    if out:
        out.write_text(result.text)
        typer.echo(f"Wrote {out}")
    else:
        typer.echo(result.text)
    if sources:
        src = (out or input_path).with_suffix(".sources.md")
        src.write_text(result.sources_markdown())
        typer.echo(f"Wrote {src}")
    if diagnostics:
        typer.echo("\n--- diagnostics ---\n" + result.report())


@app.command()
def score(
    person: str,
    paths: list[Path] = typer.Argument(..., help="One or more texts to score (.md, .txt, .docx, .pdf)."),
):
    """How much does a text sound like you? Compares it with your own documents (runs locally)."""
    from voice.check import score_text
    from voice.ingest.loaders import load_path

    for path in paths:
        doc = load_path(path)[0]
        text = "\n\n".join(p.text for p in doc.paragraphs)
        typer.echo(f"== {path.name} ({len(text.split())} words)")
        for line in score_text(person, text).lines():
            typer.echo(line)
        typer.echo("")


@app.command()
def gaps(person: str):
    """Show what your profile is missing (purposes, openings/conclusions, volume)."""
    from voice.store import PersonStore
    from voice.trainer.gaps import find_gaps

    store = PersonStore(person)
    hold = store.holdout_ids()
    docs = [d for d in store.load_documents() if d.id not in hold]
    try:
        prof = store.load_profile()
    except FileNotFoundError:
        prof = None
    found = find_gaps(docs, prof)
    if not found:
        typer.echo("No obvious gaps.")
    for g in found:
        typer.echo(f"- {g.describe()}")
    typer.echo(f"\nFill them with: voice train {person}")


@app.command()
def train(
    person: str,
    n: int = typer.Option(8, help="Number of prompts in this session."),
    offline: bool = typer.Option(False, help="Use built-in prompts instead of asking the LLM to write them."),
):
    """Short writing prompts that fill gaps in your profile (about 5 minutes)."""
    from voice.trainer.session import run_session, summary_lines

    llm = None
    if not offline:
        from voice.generate.llm import LLMError, get_llm

        try:
            llm = get_llm()
        except LLMError as e:
            typer.secho(f"{e}\nUsing built-in prompts instead.", fg="yellow")
    try:
        res = run_session(person, n=n, llm=llm)
    except ValueError as e:
        raise typer.Exit(str(e)) from e
    except (KeyboardInterrupt, EOFError):
        typer.echo(f"\nStopped. Your answers so far are saved; run `voice profile {person}` to fold them in.")
        raise typer.Exit(1) from None
    typer.echo("")
    for line in summary_lines(res):
        typer.echo(line)


@app.command("save-edit")
def save_edit(
    person: str,
    original: Path = typer.Argument(..., help="The rewrite the tool produced."),
    edited: Path = typer.Argument(..., help="Your corrected version."),
):
    """Save your corrections to a rewrite as training pairs (trainer prompt type 6)."""
    from voice.trainer.edits import save_edit_pairs

    n = save_edit_pairs(person, original.read_text(), edited.read_text())
    typer.echo(f"Saved {n} edited paragraph pair(s).")


if __name__ == "__main__":
    app()
