/* Exercise the actual dashboard placement path without a browser or dependencies. */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const vendorSource = fs.readFileSync(path.join(__dirname, '../src/vision/web/vendor/cytoscape.min.js'), 'utf8');

const source = fs.readFileSync(path.join(__dirname, '../src/vision/web/dashboard.js'), 'utf8');
// Load the production spatial helpers and renderTree, keeping its real cy.add and
// layout calls. The browser-only details panel is irrelevant to node placement.
const treeCode = source.slice(source.indexOf('function nodeBox('), source.indexOf('function showNodeDetails('));

function renderer(trajectory) {
  const picker = {replaceChildren() {}, value: ''};
  const context = vm.createContext({
    setTimeout, clearTimeout, console, run: {trajectory}, image: {width: 256, height: 256}, index: 0,
    treeNodes: [], treeSignature: '', selectedNode: null,
    motion: {matches: true},
    document: {createElement: () => ({})},
    $: () => picker,
    showNodeDetails() {},
  });
  // Keep Cytoscape and application coordinate objects in the same JS realm,
  // matching a browser; Cytoscape uses realm-specific plain-object detection.
  vm.runInContext(vendorSource, context);
  vm.runInContext('var cy = cytoscape({headless:true, layout:{name:"preset"}});', context);
  const cy = context.cy;
  vm.runInContext(treeCode, context);
  return {cy, context, render(index) { context.index = index; context.renderTree(); }};
}

function assertSeparated(cy) {
  const positions = cy.nodes().map(node => ({id: node.id(), ...node.position()}));
  assert.equal(new Set(positions.map(p => `${p.x},${p.y}`)).size, positions.length,
    'each displayed arm must occupy its own position');
  const root = cy.getElementById('0').position();
  const children = [0, 1, 2, 3].map(q => cy.getElementById(`0_${q}`).position());
  assert(children.every(child => child.y > root.y), 'root must be above its children');
  assert.deepEqual(children.map(child => child.x), [...children.map(child => child.x)].sort((a, b) => a-b),
    'quadrants must remain ordered TL, TR, BL, BR');
}

function node(id, parent, depth, visits = 0, mean = 0) {
  return {node_id: id, parent_id: parent, depth, visits, mean_reward: mean, bbox: [0,0,256,256]};
}

test('production tree renderer keeps all four new arms separate from their parent', () => {
  const root = node('0', null, 0, 1, .1);
  const children = [0,1,2,3].map(q => node(`0_${q}`, '0', 1, q === 0 ? 1 : 0, q === 0 ? .8 : 0));
  const dashboard = renderer([
    {node_id:'0', tree_nodes:[root], active_path:['0']},
    {node_id:'0_0', tree_nodes:[{...root, visits:2, mean_reward:.45}, ...children], active_path:['0','0_0']},
  ]);
  try {
    dashboard.render(0);
    dashboard.render(1);
    assert.equal(dashboard.cy.nodes().length, 5);
    assertSeparated(dashboard.cy);
    assert.equal(dashboard.cy.edges('.active').length, 1);
    assert.equal(dashboard.cy.nodes('.active').length, 2);
    // A reward-only update must not collapse or reorder the existing positions.
    dashboard.render(1);
    assertSeparated(dashboard.cy);
  } finally { dashboard.cy.destroy(); }
});

test('legacy replay reconstructs only the selected prefix and removes future expansions on rewind', () => {
  const dashboard = renderer([
    {node_id:'0', reward:.1},
    {node_id:'0_0', reward:.8},
    {node_id:'0_0_3', reward:.9},
  ]);
  try {
    dashboard.render(1);
    assert.equal(dashboard.cy.nodes().length, 5);
    assertSeparated(dashboard.cy);
    assert.equal(dashboard.cy.getElementById('0_0_3').length, 0);
    let root = dashboard.context.treeNodes.find(n => n.node_id === '0');
    assert.equal(root.visits, 2);
    assert.equal(root.mean_reward, .45);
    dashboard.render(2);
    assert.equal(dashboard.cy.nodes().length, 9);
    assertSeparated(dashboard.cy);
    root = dashboard.context.treeNodes.find(n => n.node_id === '0');
    assert.equal(root.visits, 3);
    dashboard.render(1);
    assert.equal(dashboard.cy.nodes().length, 5);
    assert.equal(dashboard.cy.getElementById('0_0_3').length, 0);
    assertSeparated(dashboard.cy);
  } finally { dashboard.cy.destroy(); }
});

test('telemetry uses real attempts, preserves unknown pricing, and labels absence certainty', () => {
  const elements = new Map();
  const element = id => { if (!elements.has(id)) elements.set(id, {textContent:''}); return elements.get(id); };
  const entry = {total_calls:20, depth:1, reward:0, is_leaf:true, response:{target_detected:false, confidence:.99}};
  const context = vm.createContext({
    $:element, run:{mode:'ember', budget:24, trajectory:[entry]},
    index:0, live:false, fmt:value=>Number(value).toFixed(3),
  });
  const metricCode = source.slice(source.indexOf('function updateTelemetry('), source.indexOf('function select('));
  vm.runInContext(metricCode, context);
  context.updateTelemetry(entry);
  assert.equal(element('cost').textContent, 'Unknown');
  assert.equal(elements.has('savings'), false);
  assert.equal(element('confidenceLabel').textContent, 'Absence confidence');
  assert.equal(element('confidence').textContent, '99%');
  context.run.cost_per_call_usd_estimate = .002;
  context.updateTelemetry(entry, 22);
  assert.equal(element('calls').textContent, '22 / 24');
  assert.equal(element('cost').textContent, '$0.0440');
  assert.equal(element('costLabel').textContent, 'Estimated API cost');
  context.run.mode = 'mock';
  context.updateTelemetry(entry);
  assert.equal(element('cost').textContent, '$0.0000');
});

test('ground truth reveals an offscreen reference and restores the previous camera', () => {
  const elements = new Map();
  const element = id => {if(!elements.has(id))elements.set(id,{checked:false,scrollIntoView(){this.scrolled=true;}});return elements.get(id);};
  element('truth').checked=true;element('follow').checked=true;
  let focused, stopped=0;
  const context=vm.createContext({$:element,run:{ground_truth:{bbox:[1156,2766,1172,2782]}},
    zoom:4,pan:{x:300,y:400},truthView:null,truthFocused:false,selectedNode:'0_0',camera:{},motion:{matches:true},
    stop(){stopped++;},renderTree(){},draw(){},drawProbabilityMap(){},detectionFocus:box=>box,
    focusBox(box){focused=box;context.zoom=20;context.pan={x:0,y:0};},
  });
  vm.runInContext(source.slice(source.indexOf('function toggleTruth('),source.indexOf('function draw(')),context);
  context.toggleTruth();
  assert.deepEqual(focused,[1156,2766,1172,2782]);
  assert.equal(stopped,1);assert.equal(context.truthFocused,true);
  assert.equal(element('follow').checked,false);assert.equal(element('viewport').scrolled,true);
  element('truth').checked=false;context.toggleTruth();
  assert.equal(context.zoom,4);assert.equal(context.pan.x,300);assert.equal(context.pan.y,400);
  assert.equal(context.truthFocused,false);assert.equal(element('follow').checked,true);
  context.run={};element('truth').checked=true;context.toggleTruth();
  assert.equal(element('truth').checked,false);assert.equal(stopped,1);
});

test('uploaded runs explain why ground truth is unavailable', () => {
 const nodes=new Map();const element=id=>{if(!nodes.has(id))nodes.set(id,{parentElement:{}});return nodes.get(id);};
 const context=vm.createContext({$:element,run:{mode:'mock',trajectory:[],total_calls:1},image:{width:128,height:128}});
 vm.runInContext(source.slice(source.indexOf('function metadata('),source.indexOf('function emptyInspection(')),context);
 context.metadata();
 assert.equal(element('truth').disabled,true);
 assert.equal(element('truthNote').textContent,'Ground truth unavailable');
 assert.match(element('truth').parentElement.title,/Uploaded images/);
 context.run.ground_truth={bbox:[1,1,4,4]};context.metadata();
 assert.equal(element('truth').disabled,false);
 assert.equal(element('truthNote').textContent,'Reveal reference target');
});

test('Bayesian map uses current posterior and does not render the UCB tree', () => {
 const base=[node('0',null,0,1,.9),...Array.from({length:4},(_,q)=>node(`0_${q}`,'0',1,0,0))];
 const first={'0':.9,'0_0':.225,'0_1':.225,'0_2':.225,'0_3':.225};
 const after={'0':.96,'0_0':.04,'0_1':.04,'0_2':.84,'0_3':.04};
 const entry=(belief,before)=>({node_id:'0_2',policy:'bayesian',belief_before:before,belief_after:belief,absent_probability:1-belief['0'],tree_nodes:base.map(n=>({...n,posterior_probability:belief[n.node_id]})),active_path:['0','0_2']});
 const dashboard=renderer([entry(first,first),entry(after,first)]);
 try{
  dashboard.render(0);const initial=dashboard.context.colorFor(dashboard.context.treeNodes.find(n=>n.node_id==='0_2'));
  dashboard.render(1);const focused=dashboard.context.colorFor(dashboard.context.treeNodes.find(n=>n.node_id==='0_2'));assert.equal(dashboard.cy.nodes().length,0);
  assert.notEqual(initial,focused,'an unvisited node must reflect posterior mass');
  const rows=dashboard.context.beliefRows(dashboard.context.run.trajectory[1]);
  assert.equal(rows[2].before,.225);assert.equal(rows[2].after,.84);
  assert(Math.abs(rows.reduce((sum,row)=>sum+row.after,0)-1)<1e-12);
  dashboard.render(0);assert.equal(dashboard.context.colorFor(dashboard.context.treeNodes.find(n=>n.node_id==='0_2')),initial);
  assert.equal(dashboard.context.posteriorFor(dashboard.context.treeNodes.find(n=>n.node_id==='0_2')),.225);
 }finally{dashboard.cy.destroy();}
});

test('Bayesian heatmap frontier excludes overlapping parents', () => {
 const dashboard=renderer([{node_id:'0',reward:0}]);
 try{
  const nodes=[node('0',null,0),...Array.from({length:4},(_,q)=>node(`0_${q}`,'0',1)),...Array.from({length:4},(_,q)=>node(`0_2_${q}`,'0_2',2))];
  const ids=Array.from(dashboard.context.frontierNodes(nodes),n=>n.node_id);
  assert.equal(ids.length,7);assert(!ids.includes('0'));assert(!ids.includes('0_2'));
  assert(ids.includes('0_2_3'));assert(ids.includes('0_0'));
 }finally{dashboard.cy.destroy();}
});

test('Bayesian probability strip labels assumptions and selected lookahead correctly', () => {
 const nodes=new Map();const element=id=>{if(!nodes.has(id))nodes.set(id,{textContent:'',style:{},setAttribute(){}});return nodes.get(id);};
 const current={node_id:'0_2',policy:'bayesian',belief_before:{'0':.9,'0_0':.225,'0_1':.225,'0_2':.225,'0_3':.225},belief_after:{'0':.96,'0_0':.04,'0_1':.04,'0_2':.84,'0_3':.04},absent_probability:.04,belief_entropy:.7,action_value:.62,selection_reason:'Inspect a promising region'};
 const context=vm.createContext({$:element,run:{trajectory:[current]},index:0,selectedNode:null,treeNodes:[{node_id:'0_2',bbox:[0,128,128,256],visits:1,mean_reward:.3,posterior_probability:.84}],fmt:value=>Number(value).toFixed(3),probabilityView(){}});
 vm.runInContext(source.slice(source.indexOf('function isBayesian('),source.indexOf('function colorFor(')),context);
 vm.runInContext(source.slice(source.indexOf('function renderBeliefs('),source.indexOf('function selectTree(')),context);
 context.showNodeDetails();
 assert.equal(element('treeMeanLabel').textContent,'Posterior probability');
 assert.equal(element('treeMean').textContent,'84.0%');
 assert.equal(element('selectionLabel').textContent,'Lookahead value');
 assert.equal(element('uct').textContent,'0.620');
 assert.equal(element('beliefChange2').textContent,'22.5% → 84.0%');
 assert.match(element('beliefNote').textContent,/likelihoods not calibrated/);
 context.run.trajectory=[{node_id:'0',policy:'ucb',uct_score:null}];context.renderBeliefs(context.run.trajectory[0]);
 assert.equal(element('beliefPanel').hidden,true);
});

test('probability field interpolates disjoint cells without using ground truth', () => {
 const dashboard=renderer([{node_id:'0',reward:0}]);
 try{
  const entry={policy:'bayesian',belief_before:{'0':.9,'0_0':.225,'0_1':.225,'0_2':.225,'0_3':.225},belief_after:{'0':.96,'0_0':.04,'0_1':.04,'0_2':.84,'0_2_0':.21,'0_2_1':.21,'0_2_2':.21,'0_2_3':.21,'0_3':.04},absent_probability:.04};
  const regions=dashboard.context.probabilityRegions(entry);
  assert.equal(regions.length,7);assert(!regions.some(r=>r.id==='0'||r.id==='0_2'));
  assert(Math.abs(regions.reduce((sum,r)=>sum+r.after,0)-.96)<1e-12);
  assert(Math.abs(regions.reduce((sum,r)=>sum+r.before,0)-.9)<1e-12);
  const middle=regions.reduce((sum,r)=>sum+dashboard.context.probabilityAt(r,.5),0);
  assert(Math.abs(middle-.93)<1e-12);
  dashboard.context.run.ground_truth={bbox:[100,100,120,120]};
  assert.equal(JSON.stringify(dashboard.context.probabilityRegions(entry)),JSON.stringify(regions));
 }finally{dashboard.cy.destroy();}
});

test('Bayesian presentation hides UCB chrome and offers a separate overlay control', () => {
 const elements=new Map();const el=id=>{if(!elements.has(id))elements.set(id,{hidden:false,textContent:'',classList:{toggle(name,on){this[name]=on;}}});return elements.get(id);};
 const entry={policy:'bayesian',node_id:'0_2',belief_before:{'0_2':.2},belief_after:{'0_2':.8},absent_probability:.1,selection_reason:'Follow the evidence'};
 const context=vm.createContext({$:el,run:{trajectory:[entry]},index:0,selectedNode:null});
 vm.runInContext(source.slice(source.indexOf('function isBayesian('),source.indexOf('function posteriorFor(')),context);
 vm.runInContext(source.slice(source.indexOf('function probabilityView('),source.indexOf('function renderTree(')),context);
 context.probabilityView(entry);
 assert.equal(el('decisionPane').classList['bayesian-view'],true);
 assert.equal(el('decisionTitle').textContent,'Probability field');
 assert.equal(el('probabilityMap').hidden,false);
 assert.equal(el('probabilityOverlayControl').hidden,false);
 context.probabilityView({policy:'ucb'});
 assert.equal(el('decisionPane').classList['bayesian-view'],false);
 assert.equal(el('probabilityMap').hidden,true);
 assert.equal(el('probabilityOverlayControl').hidden,true);
});

function predictionHelpers() {
 const context=vm.createContext({});
 vm.runInContext(source.slice(source.indexOf('function detectionBox('),source.indexOf('function paintPrediction(')),context);
 return context;
}

test('predicted boxes map patch pixels into absolute image coordinates and back into crops', () => {
 const helpers=predictionHelpers();
 const entry={step:1,node_id:'0_2',is_leaf:true,bbox:[100,200,300,300],patch_size:[100,50],response:{target_detected:true,confidence:.98,bbox_within_crop:[10,5,20,10]}};
 const box=helpers.detectionBox(entry);
 assert.deepEqual(Array.from(box),[120,210,140,220]);
 const prediction=helpers.bestPrediction([entry],0);
 assert.deepEqual(Array.from(helpers.predictionWithinCrop(prediction,entry)),[10,5,20,10]);
 assert.equal(helpers.predictionWithinCrop(prediction,{bbox:[0,0,50,50],patch_size:[50,50]}),null);
 assert.equal(helpers.detectionBox({...entry,response:{...entry.response,bbox_within_crop:[0,0,101,1]}}),null);
});

test('predictions persist after misses but rewind never exposes future predictions', () => {
 const helpers=predictionHelpers();
 const hit=(step,confidence,x)=>({step,node_id:`0_${step}`,is_leaf:true,bbox:[100,200,200,300],patch_size:[100,100],response:{target_detected:true,confidence,bbox_within_crop:[x,2,x+5,8]}});
 const miss={step:3,node_id:'0_0',is_leaf:true,bbox:[0,0,100,100],response:{target_detected:false,confidence:.99,bbox_within_crop:null}};
 const entries=[hit(1,.7,1),hit(2,.97,10),miss,hit(4,.99,20)];
 assert.equal(helpers.bestPrediction(entries,-1),null);
 assert.equal(helpers.bestPrediction(entries,0).qualified,false);
 assert.equal(helpers.bestPrediction(entries,2).entry.step,2);
 assert.equal(helpers.bestPrediction(entries,2).qualified,true);
 assert.deepEqual(Array.from(helpers.bestPrediction(entries,2).box),[110,202,115,208]);
 assert.equal(helpers.bestPrediction(entries,3).entry.step,4);
 assert.equal(helpers.bestPrediction(entries,0).entry.step,1);
 // Final result/ground-truth metadata are never inputs to prediction selection.
 const onlyGroundTruth={ground_truth:{bbox:[1,1,2,2]},trajectory:[]};
 assert.equal(helpers.bestPrediction(onlyGroundTruth.trajectory,0),null);
});

test('calibration labels distinguish empirical Ember, diagnostic profiles, and heuristic fallback', () => {
 const context=vm.createContext({run:{mode:'ember'}});
 vm.runInContext(source.slice(source.indexOf('function calibrationLabel('),source.indexOf('function posteriorFor(')),context);
 assert.match(context.calibrationLabel(),/likelihoods not calibrated/);
 context.run.observation_model={calibrated:true,calibration_provider:'ember',calibration_image_count:20};
 assert.match(context.calibrationLabel(),/learned from separate calibration data \(20 images\)/);
 context.run.observation_model={calibrated:false,calibration_provider:'mock'};
 assert.match(context.calibrationLabel(),/diagnostic calibration only/);
 context.run.observation_model={calibrated:false,calibration_provider:'ember',likelihood_status:'partial fit; overview uses heuristic fallback'};
 assert.match(context.calibrationLabel(),/partial fit.*heuristic fallback/);
});

test('recorded cost follows the selected step and rewinds without future usage', () => {
  const elements = new Map();
  const $ = id => {if(!elements.has(id))elements.set(id,{});return elements.get(id);};
  const entry = {total_calls:1,depth:0,reward:.2,is_leaf:false,response:{target_probability:.2},cumulative_usage:{input_tokens:1000,output_tokens:200},cumulative_cost_usd_estimate:.0002};
  const later = {...entry,total_calls:2,cumulative_cost_usd_estimate:.0005};
  const context=vm.createContext({$,run:{mode:'ember',replay:true,budget:150,trajectory:[entry,later]},index:0,live:false,fmt:String});
  vm.runInContext(source.slice(source.indexOf('function updateTelemetry('),source.indexOf('function select(')),context);
  context.updateTelemetry(later);assert.equal($('cost').textContent,'$0.00050');
  context.updateTelemetry(entry);assert.equal($('cost').textContent,'$0.00020');
  assert.match($('costNote').textContent,/1,000 input \/ 200 output/);
});

test('replay selection autoplays only after loading succeeds and busy state clears', async () => {
 const elements=new Map();const $=id=>{if(!elements.has(id))elements.set(id,{style:{},value:'demo'});return elements.get(id);};
 let starts=0;
 const context=vm.createContext({$,initializing:false,live:false,caseBusy:false,showcase:{cases:[{id:'demo',query:'plane',replay_url:'/replay'}]},
   stop(){},controls(){},fetch:async()=>({ok:true,json:async()=>({image_size:[100,100],trajectory:[{}]})}),loadImage:async()=>({width:100,height:100}),
   validateEntry(){},clearView(){},metadata(){},modeHelp(){},resize(){},select(){},showError(){},
   play(){assert.equal(context.caseBusy,false);starts++;},
 });
 vm.runInContext(source.slice(source.indexOf('async function loadCase('),source.search(/\$\(['"]casePicker['"]\)\.onchange/)),context);
 await context.loadCase();assert.equal(starts,1);assert.equal(context.run.replay,true);assert.equal($('follow').checked,true);
 context.fetch=async()=>({ok:false});await context.loadCase();assert.equal(starts,1);
});

test('recorded playback uses recorded next-request duration with safe fallback', () => {
 const context=vm.createContext({$:()=>({value:'recorded'}),run:{trajectory:[{}, {request_elapsed_seconds:2.5}]},index:0});
 vm.runInContext(source.slice(source.indexOf('function playbackDelay('),source.indexOf('function schedule(')),context);
 assert.equal(context.playbackDelay(),2500);context.run.trajectory[1]={};assert.equal(context.playbackDelay(),1100);
});
