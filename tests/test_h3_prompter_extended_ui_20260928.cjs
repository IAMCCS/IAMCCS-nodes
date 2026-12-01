const fs = require('fs');
const assert = require('assert');
const source = fs.readFileSync(require('path').join(__dirname, '..', 'web', 'iamccs_prompter_ui.js'), 'utf8');
const settings = fs.readFileSync(require('path').join(__dirname, '..', 'web', 'iamccs_h3_settings_pro_ui.js'), 'utf8');
const shotboard = fs.readFileSync(require('path').join(__dirname, '..', 'web', 'iamccs_minimax_h3_shotboard_ui.js'), 'utf8');

for (const preset of ["fl2va:continuous", "fl2va:evolving", "t2va:continuous", "t2va:evolving"]) {
  assert.ok(source.includes(`["${preset}",`), `Both mode pickers need ${preset}`);
}
assert.ok(source.includes('const headerMode = makeModePicker()'));
assert.ok(source.includes('select:makeModePicker()'));
assert.doesNotMatch(source, /const conditioningMode =|new Option\("DEFAULT", "default"\)/,
  'The old standalone conditioning dropdown is removed');
assert.doesNotMatch(source, /const continuousBtn = button|const evolvingBtn = button/,
  'Separate Continuous/Evolving buttons must stay removed');
assert.doesNotMatch(source, /actions\.append\(exampleSelect, exampleBtn/,
  'Stock example controls must stay out of the production toolbar');
assert.match(source, /const zoom = button\("\+", "iamccs-pr-zoom-btn"\)/,
  'Textarea expander must be a plus button');
assert.match(source, /padding-right:54px!important/,
  'Textarea must reserve room for the expander');
assert.match(source, /right:19px!important/,
  'Expander must stay left of the native scrollbar');
assert.match(source, /\.iamccs-pr-ai \.iamccs-pr-zoom-btn\{[^}]*width:25px!important[^}]*min-width:25px!important[^}]*padding:0!important/s,
  'AI panel expanders must override the full-width AI button rule');
assert.match(source, /Use positive language; do not write negative prompt lists|extractTimedEvolvingLines/,
  'Extended evolving UI contract must remain present');
assert.doesNotMatch(source, /using “0-8 seconds: action” for the first range and “At 8 seconds action” for each later change/,
  'Extended evolving AI rewrite must not hardcode 8-second phase templates');
const rewrite = source.slice(source.indexOf('const performAIRewrite'), source.indexOf('const renderLocalPrompts'));
assert.ok(rewrite.includes('timed = validateCanonicalEvolvingTimeline(rawTimed);'),
  'Translation must not use the connected Shotboard duration as a maximum');
const functions = source.slice(source.indexOf('function canonicalEvolvingTagText'), source.indexOf('const actingBlockPattern'));
const parse = new Function(functions + '\nreturn { parseEvolvingTimeline, validateCanonicalEvolvingTimeline, evolvingInjectionDuration };')();
const longTake = "0-7.5 seconds: He holds his gaze.\n7.5-18 seconds: His hand tenses.\nAt 18 seconds: He looks down.";
const edited = parse.validateCanonicalEvolvingTimeline(longTake);
assert.deepStrictEqual(parse.parseEvolvingTimeline(edited).map(b => [b.start_seconds, b.end_seconds]),
  [[0, 7.5], [7.5, 18], [18, null]]);
assert.throws(() => parse.validateCanonicalEvolvingTimeline(edited, 12), /ends at 18s.*Shotboard ends at 12s/);
assert.throws(() => parse.validateCanonicalEvolvingTimeline("At 12 seconds: He blinks.", 12), /starts at 12s.*Shotboard ends at 12s/);
assert.deepStrictEqual(parse.parseEvolvingTimeline(edited, 24).map(b => b.end_seconds), [7.5, 18, 24]);
assert.throws(() => parse.validateCanonicalEvolvingTimeline("0-10 seconds: Hold still.\nAt 7 seconds: Look down."), /overlaps the next Local/);
const beatsForInject = parse.parseEvolvingTimeline("0-3 seconds: Wait.\n3-12 seconds: Look down.\n12-20 seconds: Look up.");
assert.equal(parse.evolvingInjectionDuration(beatsForInject, 12), 20);
assert.equal(parse.evolvingInjectionDuration(beatsForInject, 24), 24);
assert.equal(parse.evolvingInjectionDuration(parse.parseEvolvingTimeline(edited), 12), 28.5);
const shotboardBridge = shotboard.slice(shotboard.indexOf('    node._iamccsMiniMaxSetConditioningSchedule ='),
  shotboard.indexOf('    const applyExternalTimelineData'));
const makeBridge = new Function('node', 'timeline', 'setDurationSeconds', 'durationFloorSeconds', 'writeTimeline', 'draw',
  'isTimelineImageSegment', shotboardBridge + '\nreturn node._iamccsMiniMaxSetConditioningSchedule;');
const mockTimeline = {duration_seconds:12, frame_rate:24, segments:[]};
const mockNode = {widgets:[{name:'task_mode',value:'fl2va_extended_av'}]};
const settingsNode = {widgets:[{name:'duration_seconds',value:12}], properties:{}, _iamccsH3InitializedFromShotboardId:'board'};
mockNode.id = 'board';
const settingsSyncSource = shotboard.slice(shotboard.indexOf('    syncShotboardToExternalH3Settings = ('),
  shotboard.indexOf('    node._iamccsSyncShotboardToExternalH3Settings ='));
const makeSettingsSync = new Function('node', 'timeline', 'linkedH3SettingsNode', 'getWidget', 'sameH3SettingsValue',
  'emitH3SettingsChanged', 'let syncingExternalH3Settings = false, syncShotboardToExternalH3Settings;\n' +
  settingsSyncSource + '\nreturn syncShotboardToExternalH3Settings;');
const syncSettings = makeSettingsSync(mockNode, mockTimeline, () => settingsNode,
  (n, name) => n.widgets.find(w => w.name === name), Object.is, () => {});
const schedule = makeBridge(mockNode, mockTimeline, value => { mockTimeline.duration_seconds = value; }, () => 0,
  () => syncSettings('timeline_write', {durationSeconds:mockTimeline.duration_seconds, frameRate:24}), () => {}, () => false);
const receipt = schedule({policy:'evolving', beats:beatsForInject, requestedDurationSeconds:20});
assert.equal(receipt.durationSeconds, 20);
assert.equal(receipt.durationExtended, true);
assert.equal(settingsNode.widgets[0].value, 20);
assert.deepStrictEqual(mockTimeline.extended_prompt_blocks.map(b => [b.start_frame, b.end_frame]), [[0,72],[72,288],[288,480]]);
schedule({policy:'continuous', requestedDurationSeconds:30});
assert.equal(mockTimeline.duration_seconds,20, 'Only Evolving inject may extend the take duration');

assert.ok(rewrite.indexOf('validateEvolvingTimelineAgainstRequest(narrativeRequest, timed)') <
  rewrite.indexOf('project.sections = rewrittenSections'),
  'AI rewrites must validate timed output before replacing the visible project fields');
assert.ok(source.includes('const second = "\\\\d+(?::\\\\d+(?:[.,]\\\\d+)?)?|\\\\d+(?:[.,]\\\\d+)?";'),
  'Narrative timed requests must recognise clock-style tokens while splitting inline phases');
assert.match(source, /const aiModelPicker = el\("select"\)/,
  'Local provider models must use an explicit select instead of a value-filtered datalist');
assert.match(source, /aiModelPicker\.replaceChildren\(\.\.\.names\.map/,
  'Every model returned by the selected provider is selectable');
assert.match(source, /aiModelPicker\.onchange[\s\S]{0,350}model selected:/,
  'Changing a local model must update the visible selected-model status');
assert.doesNotMatch(source, /const aiModelList = el\("datalist"\)/,
  'The native datalist must not hide non-matching models behind the previously selected model text');


assert.match(source, /const preview = el\("textarea", "iamccs-pr-preview"\)/,
  'Final prompt must be directly editable');
assert.match(source, /const localPreview = el\("textarea", "iamccs-pr-preview"\)/,
  'FL2VA local\/timeline queue truth must be directly editable');
assert.match(source, /project\.final_prompt_override_enabled = true/,
  'Manual final global edits must become authoritative');
assert.match(source, /project\.final_local_prompt_override_enabled = true/,
  'Manual final local edits must become authoritative');
assert.match(source, /composeFl2vaGlobalPrompt/,
  'FL2VA must have a dedicated static global prompt composer');
assert.match(source, /composeFl2vaLocalPrompt/,
  'FL2VA must have a dedicated action\/event local prompt composer');
assert.match(source, /project\?\.extended_conditioning_policy === "continuous"[\s\S]{0,120}return "";/,
  'Continuous mode must not compose a local prompt');
assert.match(source, /continuous_action:[\s\S]{0,500}Do not divide it into timed phases or local prompts/,
  'Continuous mode must express one uninterrupted user action in GLOBAL');
assert.ok(source.includes('Put the action in ${requestMode === "t2va" ? "SHOT_LIST" : "ACTION"}'),
  'Continuous REQUEST identifies the mode-specific action field alongside stable scene fields');
assert.match(source, /isExtendedContinuousRequest\) \{[\s\S]{0,350}project\.sections\.shot_list = "";[\s\S]{0,350}project\.local_prompts = \[\];/,
  'Continuous AI success must clear stale timed and local prompt divisions');
assert.match(shotboard, /selectedPolicy === "default"[\s\S]{0,500}delete timeline\.pan_h3_conditioning_v1/,
  'Returning to Default must clear any previous Extended conditioning schedule');
assert.doesNotMatch(shotboard, /extended_single_slot_right_resize/,
  'Slot drag must not alter the separately authored take duration');
assert.doesNotMatch(shotboard, /extendedSourceSlots\[0\]\.start = 0|extendedSourceSlots\[0\]\.length = durationFrames/,
  'Saving must preserve the authored extended slot bounds');
assert.match(source, /narrativeRequest === null && activePromptKey === "request"/,
  'AI on the active REQUEST must translate narrative into H3 fields');
const dragCode = shotboard.slice(shotboard.indexOf('    function edgeDragPreview('), shotboard.indexOf('    function audioDragPreview('));
const runDrag = new Function('node', 'timeline', 'cloneSegments', 'clampSegment', 'normalizeTimelineDragPreviewItems', dragCode + '\nreturn edgeDragPreview;');
for (const mode of ['fl2va_extended_av', 't2va_continuous', 'i2va']) {
  const drag = runDrag({widgets:[{name:'task_mode',value:mode}]}, {}, items=>items.map(x=>({...x})), x=>x, x=>x);
  const rows = drag([{id:'a',type:'image',start:0,length:720}], 'a', -24, 'right', 960);
  assert.equal(rows[0].length, mode === 'i2va' ? 362 : 696, mode + ' right resize');
  const left = drag([{id:'a',type:'image',start:0,length:720}], 'a', 24, 'left', 960);
  assert.equal(left[0].start, mode === 'i2va' ? 358 : 24, mode + ' left resize');
}
assert.match(source, /validateEvolvingTimelineAgainstRequest\(narrativeRequest, timed\)/,
  'Evolving AI rewrite must validate immutable user timestamps');
assert.doesNotMatch(source, /using [“"]0-8 seconds: action[”"]/i,
  'Evolving AI rewrite must not hardcode an 8-second schedule');


assert.doesNotMatch(source, /fl2va:\s*["']action["']/,
  'Visual Story / Global+Locals must never place an FL2VA global prompt into ACTION');
assert.match(source, /final_prompt_override_enabled = Boolean\(globalText\)/,
  'FL2VA Visual Story global text must feed the editable final GLOBAL prompt');
assert.match(source, /const sourceText = project\.extended_conditioning_policy === "evolving" \? finalLocalPrompt : ""/,
  'Extended Evolving must parse the editable FINAL LOCAL timeline as queue truth');
assert.match(source, /function canonicalizeEvolvingTimeline\(/,
  'Extended Evolving must canonicalize malformed AI timelines before queue');
assert.match(source, /function validateCanonicalEvolvingTimeline\(/,
  'Extended Evolving must reject non-canonical carried-state prompting');
assert.match(source, /function validateEvolvingGlobalPrompt\(/,
  'Extended Evolving must reject timed or negative action syntax in GLOBAL');
assert.match(source, /Start each LOCAL line with its time or range/,
  'AI authoring contract must require timestamp-first phase grammar');
assert.match(source, /Use only canonical \[ONSET ONCE\]/i,
  'AI authoring contract must prohibit legacy tag aliases');


assert.match(source, /iamccs-pr-field-tools/,
  'Per-field AI and AUDIO LINE controls must live in a dedicated compact toolbar');
assert.match(source, /\.iamccs-pr-field-ai\{[^}]*width:auto!important[^}]*height:25px!important[^}]*max-height:25px!important[^}]*flex:0 0 auto!important/s,
  'Per-field action buttons must remain compact and must not stretch over textareas');
assert.match(source, /iamccs-pr-request-actions/,
  'REQUEST actions must be isolated in their own compact toolbar');

for (const hidden of ['latent_go_ahead', 'longvid_motion_context', 'longvid_continuous_guided', 'longvid_masked_loop_guided', 'guided_av_loop_experimental']) {
  assert.match(settings, new RegExp(`HIDDEN_MODES[^;]+${hidden}`), `${hidden} must stay hidden in Settings PRO`);
}
assert.match(settings, /HIDDEN_MODES[^;]+"longvid_guides"/, 'Legacy positioned guide presets stay hidden');
assert.match(settings, /"t2va_continuous"[^\n]+Prompter Evolving adds timed Local blocks/);
assert.match(settings, /key === "longvid_guides"[\s\S]{0,300}longvid_pianosequenza_2stage_enabled", true/,
  'LongVid positioned guided must activate the two-stage path');
console.log('Prompter + Settings PRO Extended UI regression tests OK');
