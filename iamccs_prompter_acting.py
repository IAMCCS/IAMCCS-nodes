# SPDX-License-Identifier: GPL-3.0-or-later
"""Protect authored acting cues while the H3 writer places them."""

import re


ACTING_BLOCK = re.compile(
    r'(?:<Subject\s+(?P<subject>[1-9][0-9]*)>\s+got the following emotion:\s*)?'
    r'<emo\b(?P<options>[^>]*)>(?P<body>.*?)</emo\s*>', re.I | re.S,
)
ACTING_TAG = re.compile(r'</?emo\b', re.I)
ACTING_REF = re.compile(r'__IAMCCS_ACTING_[0-9]+__')


def prepare_acting(text):
    if not text or not ACTING_TAG.search(text):
        return text, {}
    cues = {}

    def replace(match):
        body = match['body'].strip()
        if not body or ACTING_TAG.search(body) or ACTING_REF.search(body):
            raise ValueError('Each acting block needs a subject number and a single complete acting description.')
        description = render_acting(match[0])
        if not re.match(r'<Subject\s+[1-9][0-9]*>\s*:\s*\S', description, re.I):
            raise ValueError('Start each acting description with its selected <Subject N>: label.')
        ref = f'__IAMCCS_ACTING_{len(cues) + 1}__'
        cues[ref] = (match[0], description)
        return ref

    if ACTING_REF.search(text):
        raise ValueError('The acting reference prefix is reserved. Use the Inject Acting button to add a preset.')
    brief = ACTING_BLOCK.sub(replace, text)
    if ACTING_TAG.search(brief):
        raise ValueError('Close each acting block with </emo> before submitting REQUEST.')
    return brief, cues


def acting_instructions(cues, placement):
    if not cues:
        return ''
    context = '\n'.join(f'{ref} describes visual acting for {description}' for ref, (_, description) in cues.items())
    return (
        '\nProtected acting directions: place each reference exactly once, as a standalone sentence at the authored time, '
        'in the same phase or numbered local prompt as its surrounding action. Keep the subject association. '
        'Use the reference exactly as written. Do not paraphrase, spell out, or copy the acting description in the output. '
        'The program restores its original text. Keep any supplied audio and dialogue timing authoritative. '
        f'{placement}\n{context}'
    )


def restore_acting(fields, cues, allowed):
    if not cues:
        return fields
    refs = []
    for key, value in fields.items():
        if ACTING_TAG.search(value):
            raise ValueError('The writer emitted an acting tag instead of a reference. Retry REQUEST.')
        found = ACTING_REF.findall(value)
        if found and key not in allowed:
            raise ValueError('The writer put an acting reference outside the selected visual field. Retry REQUEST.')
        refs.extend(found)
    invalid = [ref for ref in sorted(set(refs) | set(cues)) if ref not in cues or refs.count(ref) != 1]
    if invalid:
        raise ValueError('The writer omitted or duplicated an acting reference. Retry REQUEST.')
    pattern = re.compile(ACTING_REF.pattern + r'\.?')
    return {key: pattern.sub(lambda match: cues[match[0].rstrip('.')][0], value) for key, value in fields.items()}


def render_acting(text):
    def render(match):
        if match['subject']:
            return f'<Subject {match["subject"]}>: {match["body"].strip()}'
        subject = re.search(r'\bsubject="([1-9][0-9]*)"', match['options'], re.I)
        return f'<Subject {subject[1]}>: {match["body"].strip()}' if subject else match['body'].strip()

    return ACTING_BLOCK.sub(render, text)
