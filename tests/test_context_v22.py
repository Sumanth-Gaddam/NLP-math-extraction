"""Synthetic engineering regressions; none of these are scientific annotations."""
import copy
from pathlib import Path
import random

from lxml import html
import pytest

from astra.equation_context_v22 import (Rendered, build_paper, excluded, math_end, native_groups,
                     render, replay, select, spans, verify_selected, well_formed)
from astra.equation_names_v22 import choose, valid_name


def item(text, **overrides):
    """Construct an explicitly synthetic sentence candidate."""
    return dict(text=text, paragraph=0, start=0, end=len(text), links=[], role="lead",
                owned=True, ownership="unique_adjacent_occurrence", distance=0,
                overlap=1, shared=False) | overrides


@pytest.mark.parametrize("markup", [
    '<span class="ltx_note">not prose</span>',
    '<span class="ltx_note_outer"><sup>1</sup><span class="ltx_note_content">not prose</span></span>',
    '<aside role="doc-footnote">not prose</aside>',
    '<a role="doc-noteref" href="#fn">1</a>',
    '<span class="footnote">not prose</span>',
    '<script>not prose</script>',
    '<span aria-hidden="true">not prose</span>',
])
def test_structural_notes_preserve_tail(markup):
    """Drop the note, not the qualification in its following tail."""
    p = html.fromstring('<p>The energy' + markup + ' (including noise) is conserved.</p>')
    result = render(p)
    assert result.text == 'The energy (including noise) is conserved.'
    assert replay(p.getroottree(), result)
    assert len(result.exclusions) == 1


def test_note_ancestor_and_class_boundary():
    """Exclude paragraphs inside notes but keep similarly named science classes."""
    p = html.fromstring('<div class="ltx_note"><p>Hidden prose.</p></div>')[0]
    assert render(p).text == ''
    p = html.fromstring('<p>A <span class="footnote-worthy">scientific</span> fact.</p>')
    assert render(p).text == 'A scientific fact.'


@pytest.mark.parametrize("text", [
    r'The energy $x_{i. j}$ is conserved.',
    r'The energy $$x_{i. j} + y$$ is conserved.',
    r'The energy \(x_{i. j}\) is conserved.',
    r'The energy \[x_{i. j}\] is conserved.',
    r'The energy $\text{cost \$5} + x$ is conserved.',
    r'The energy $\begin{aligned}x&=y\\z&=w\end{aligned}$ is conserved.',
    r'The energy $\left\{x\right.$ is conserved.',
    'The energy (e.g. at equilibrium (with noise)) is conserved.',
    'See Eq. 2 for the conserved energy.',
    'The energy is 3.14 units.',
    'The energy [including noise] is conserved.',
    r'The cost is \$5 and energy is conserved.',
])
def test_complete_scientific_sentences(text):
    """Protect mathematics, parentheticals, decimals and abbreviations together."""
    assert [text[a:b] for a, b in spans(text)] == [text]
    assert well_formed(text)


@pytest.mark.parametrize("text", [
    '', r'Energy $x_{i}', r'Energy $x_{i$.', r'Energy $$x$.',
    r'Energy \(x.', r'Energy \[x\).', 'Energy (with noise.', 'Energy }{.',
    r'Energy $\begin{a}x\end{b}$.', r'Energy $\left(x$.',
    'Energy � is conserved.', 'Energy ends in \\', r'Energy \) is conserved.',
])
def test_malformed_abstention(text):
    """Malformed suffixes must not become partial mathematical statements."""
    assert not well_formed(text)
    assert select([item(text)])[0] is None


def test_prior_good_sentence_survives_malformed_tail():
    """Earlier complete sentences remain usable after a malformed suffix."""
    text = 'Energy is conserved. Broken $x_{'
    assert [text[a:b] for a, b in spans(text)] == ['Energy is conserved.']


def test_two_sentences_and_unicode_offsets():
    """Offsets count Unicode code points and preserve nested parentheses."""
    text = 'α is energy (averaged over epochs). β denotes charge.'
    assert [text[a:b] for a, b in spans(text)] == [
        'α is energy (averaged over epochs).', 'β denotes charge.']


def test_dom_math_and_exact_replay():
    """Replay alttext and reject altered or ambiguous DOM evidence."""
    p = html.fromstring('<p>Energy <math alttext="x_{i. j}">garbled presentation</math> is conserved.</p>')
    rendered = render(p)
    assert rendered.text == 'Energy $x_{i. j}$ is conserved.'
    assert replay(p.getroottree(), rendered)
    p[0].set('alttext', 'y')
    with pytest.raises(ValueError, match='mismatch'):
        replay(p.getroottree(), rendered)


def test_missing_math_and_comment_tail():
    """Missing alttext causes abstention; comments do not erase prose tails."""
    p = html.fromstring('<p>Energy <!-- hidden -->is <math>x</math>.</p>')
    assert render(p).text == 'Energy is �.'
    assert not well_formed(render(p).text)


def test_no_arbitrary_cut_and_budget():
    """A budget can withhold a whole sentence but never truncate it."""
    text = 'The energy ' + 'bounded ' * 120 + 'is conserved.'
    assert select([item(text)])[0] == text
    assert select([item(text * 3)])[0] is None


def test_relevance_precedes_insertion_order():
    """A strong later definition outranks a long weak introductory sentence."""
    weak = item('The result ' + 'bounded ' * 100 + 'is described.', overlap=0)
    strong = item('Where $x$ denotes energy (averaged over epochs).',
                  paragraph=1, role='following', overlap=1)
    value, kept, _ = select([weak, strong])
    assert strong['text'] in value
    assert weak['text'] not in value
    assert select([strong, weak])[0] == value


def test_source_order_duplicate_and_repeat_determinism():
    """Ranks select spans; source positions determine their output order."""
    a = item('Energy is conserved.', paragraph=2)
    b = item('The mass is defined here.', paragraph=1)
    assert select([a, b, copy.deepcopy(a)])[0] == b['text'] + ' … ' + a['text']
    rng = random.Random(22)
    for _ in range(10):
        rows = [a, b, copy.deepcopy(a)]
        rng.shuffle(rows)
        assert select(rows)[0] == b['text'] + ' … ' + a['text']


def test_unowned_and_incomplete_context_rejected():
    """Foreign ownership and incomplete following text never recover a null."""
    assert select([item('Where $x$ denotes energy.', owned=False)])[0] is None
    assert select([item('Where $x$ denotes', role='following')])[0] is None
    assert select([item('Then we have:', overlap=0)])[0] is None


@pytest.mark.parametrize("name", ['Bellman equation', 'Rényi entropy', 'generalized Dirichlet distribution',
                                  'minibatch average loss-function gradient', 'cost Hamiltonian'])
def test_supported_names_retained_whole(name):
    """Directly defined whole-formula names retain all scientific modifiers."""
    value, proposals, reason = choose(name, [item('The ' + name + ' is defined as:')])
    assert value == name
    assert reason == 'retained_source_supported'
    assert proposals[0]['name'] == name


@pytest.mark.parametrize("text", [
    'Using the Bellman equation we obtain:',
    'By applying the Bellman equation, we obtain the result:',
    'The Hamiltonian and the corresponding functions satisfy:',
    'Only when an observation arrives does it update:',
    'We use a metric called the divergence equation:',
    'We define the following equation:',
])
def test_methods_are_not_equation_names(text):
    """Mere nearby mention does not license a name for the current equation."""
    assert choose('Bellman equation', [item(text)])[0] is None


def test_native_reference_name_and_conflict():
    """A precise native link licenses a name; incompatible names cause abstention."""
    text = 'The Bellman equation (1) holds.'
    a = item(text, role='reference', links=[{'target': 'q', 'start': 21, 'end': 24}],
             ownership='native_reference')
    assert choose(None, [a])[0] == 'Bellman equation'
    b = item('The conservation equation is defined as:')
    assert choose(None, [a, b])[0] is None
    assert choose(None, [dict(a, owned=False)])[0] is None


def test_shared_name_abstention():
    """A group-level name cannot silently be assigned to every row."""
    assert choose(None, [item('The Bellman equation is defined as:', shared=True)])[0] is None


def fixture_paper(tmp_path, grouped=True, foreign=False):
    """Create a tiny native document with two displayed equations and references."""
    opening = '<div id="g" class="ltx_equationgroup">' if grouped else '<div>'
    body = ('<html><body><p class="ltx_p" id="p0">The coupled equations are defined as:</p>'
            + opening + '<div class="ltx_equation" id="e1"></div>'
            '<div class="ltx_equation" id="e2"></div></div>'
            '<p class="ltx_p" id="p1">Where <math alttext="x">x</math> denotes energy.</p>'
            '<p class="ltx_p" id="p2">The energy in Eq. '
            '<a class="ltx_ref" href="#e2">2</a> is conserved.</p></body></html>')
    path = tmp_path / 'fixture.html'
    path.write_text(body)
    rows = [dict(eq_id=f'q-{i}', latex='x=y', location={'container_id': f'e{i}'},
                 context_paragraphs=[0, 1], anchors=[f'e{i}'], relation_anchors=[], labels=[str(i)])
            for i in [1, 2]]
    pars = [dict(id=f'p{i}', in_float=False, use_for_meanings=True) for i in range(3)]
    return path, rows, pars


def test_native_group_recovery_and_foreign_reference(tmp_path):
    """Shared definitions recover only through native groups; links stay owned."""
    from astra import html_reference_v14 as resolver
    path, rows, pars = fixture_paper(tmp_path)
    evidence, logs, _ = build_paper(path, rows, rows, pars, resolver)
    for eid in ['q-1', 'q-2']:
        value, selected, _ = select(evidence[eid]['items'])
        assert 'denotes energy' in value
        assert verify_selected(evidence[eid], selected, value)
    assert not any(i['role'] == 'reference' for i in evidence['q-1']['items'])
    assert any(i['role'] == 'reference' for i in evidence['q-2']['items'])
    path, rows, pars = fixture_paper(tmp_path, grouped=False)
    evidence, _, _ = build_paper(path, rows, rows, pars, resolver)
    assert select(evidence['q-1']['items'])[0] is None


def test_beyond_cap_owner_and_dangling_links(tmp_path):
    """A non-selected equation remains an owner and cannot donate its reference."""
    from astra import html_reference_v14 as resolver
    path, rows, pars = fixture_paper(tmp_path)
    evidence, logs, _ = build_paper(path, rows, rows[:1], pars, resolver)
    assert len(evidence) == 1
    assert logs[0]['target'] == 'q-2'
    assert not any(i['role'] == 'reference' for i in evidence['q-1']['items'])


def test_selected_source_tamper_fails():
    """Provenance verification rejects both span tampering and output rewriting."""
    x = item('The energy is conserved.')
    ev = {'paragraphs': {'0': {'text': x['text']}}}
    assert verify_selected(ev, [x], x['text'])
    with pytest.raises(ValueError):
        verify_selected(ev, [x], 'The energy increases.')
    with pytest.raises(ValueError):
        verify_selected(ev, [dict(x, end=3)], x['text'])
