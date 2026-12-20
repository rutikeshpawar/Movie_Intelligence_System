"use strict";
const $ = id => document.getElementById(id);
const pages = {overview:"Overview", predict:"Genre prediction", discover:"Movie discovery", evaluate:"Model evaluation"};
const state = {page:"overview", selected:null, qTimer:null, searchSeq:0, evaluated:false, dashboard:null};
const num = new Intl.NumberFormat("en-IN");
const pct = n => (Number(n)*100).toFixed(1)+"%";
const fmt = (n,d=3) => Number(n).toFixed(d);
const title = s => String(s||"").replace(/\b\w/g,c=>c.toUpperCase()).replace(/\bTv\b/g,"TV");
const h = (tag,cls,text) => {const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;};
function clear(e){e.replaceChildren();}
function show(e,visible=true){e.hidden=!visible;}
async function api(url,options={}){
  let response;
  try { response=await fetch(url,{cache:"no-store",...options}); }
  catch {throw new Error("Cannot reach the local server. Keep the application terminal running.");}
  let payload;
  try {payload=await response.json();}
  catch {throw new Error("Unexpected server response. Check the application terminal.");}
  if(!response.ok)throw new Error(payload.error||("Request failed ("+response.status+")."));
  return payload;
}
function message(id,value){const e=$(id);e.textContent=value||"";show(e,Boolean(value));}
function setBusy(btn,busy,label){btn.disabled=busy;btn.textContent=busy?"Working…":label;}
function navigate(page){
  if(!Object.hasOwn(pages,page))page="overview";
  state.page=page;
  for(const key of Object.keys(pages))show($("page-"+key),key===page);
  for(const link of document.querySelectorAll(".nav-link")){
    const on=link.dataset.page===page;link.classList.toggle("selected",on);
    if(on)link.setAttribute("aria-current","page");else link.removeAttribute("aria-current");
  }
  $("page-label").textContent=pages[page];
  $("sidebar").classList.remove("mobile-open");
  if(location.hash!=="#"+page)history.replaceState(null,"","#"+page);
  if(page==="evaluate"&&!state.evaluated)loadEvaluation();
  if(page==="discover"&&!$("search-results").children.length)searchMovies();
  window.scrollTo({top:0,behavior:"auto"});
}
document.querySelectorAll("[data-page]").forEach(b=>b.addEventListener("click",()=>navigate(b.dataset.page)));
document.querySelectorAll("[data-go]").forEach(b=>b.addEventListener("click",()=>navigate(b.dataset.go)));
$("menu-toggle").addEventListener("click",()=>$("sidebar").classList.toggle("mobile-open"));
window.addEventListener("hashchange",()=>navigate(location.hash.slice(1)));

function bar(parent,name,value,max=1,style="",text=null,threshold=null){
  const row=h("div","bar-row"), label=h("span","bar-name",name), track=h("div","bar-track"), fill=h("div","bar-fill "+style);
  const width=Math.max(0,Math.min(100,Number(value)/Math.max(max,0.00001)*100));
  fill.style.width=width+"%";track.append(fill);
  if(threshold!==null){const marker=h("span","threshold-marker");marker.style.left=Math.min(99.8,Math.max(0,threshold*100))+"%";marker.title="Threshold "+pct(threshold);track.append(marker);}
  const labelValue=h("span","bar-value",text===null?pct(value):text);row.append(label,track,labelValue);parent.append(row);
}
function tags(container,genres,kind="genre-tag"){
  for(const s of String(genres||"").split(",").map(x=>x.trim()).filter(Boolean).slice(0,6))container.append(h("span",kind,title(s)));
}
function rating(movie){const x=h("span","rating");x.append(h("span","","★"),document.createTextNode(" "+fmt(movie.vote_average||0,1)));return x;}
function movieCard(movie,recommendation=false,index=0){
  const card=h("article","movie-card"+(recommendation?" recommend-card":""));
  const top=h("div","movie-top"), heading=h("div");
  if(recommendation)heading.append(h("div","rank","RANK "+String(index+1).padStart(2,"0")));
  heading.append(h("div","movie-year",movie.release_year||"Year unavailable"),h("h3","",movie.name));
  top.append(heading,rating(movie));card.append(top);
  const ts=h("div","tags");tags(ts,movie.genre);card.append(ts);
  if(recommendation){
    const row=h("div","movie-score");row.append(h("span","","Content similarity"),h("strong","",pct(movie.similarity_score)));
    const track=h("div","bar-track"),fill=h("div","bar-fill");fill.style.width=(movie.similarity_score*100)+"%";track.append(fill);
    const final=h("div","movie-score");final.append(h("span","","Ranking score"),h("strong","",fmt(movie.final_score,3)));
    card.append(row,track,final,h("p","plot",movie.description||"No overview available."));
  }else{
    card.append(h("p","",num.format(movie.vote_count||0)+" votes"));
    const b=h("button","button secondary compact","Find similar →");b.addEventListener("click",()=>{chooseMovie(movie);navigate("discover");});card.append(b);
  }
  return card;
}
let heartbeatBusy=false, livePID=null, modelReady=false;
function setStatus(text,kind,detail=""){
  $("status-text").textContent=text;
  $("status-dot").className="status-dot "+kind;
  $("status-text").title=detail;
}
async function health(){
  if(heartbeatBusy)return;
  heartbeatBusy=true;
  try{
    const response=await api("/api/ping",{signal:AbortSignal.timeout(4000)});
    if(livePID!==response.pid||!modelReady){
      livePID=response.pid;
      try {
        await api("/api/health",{signal:AbortSignal.timeout(15000)});
        modelReady=true;
      } catch(e) {
        modelReady=false;
        setStatus("Setup required","error",e.message);
        return;
      }
    }
    setStatus("Model ready","ready");
    if(!state.dashboard)loadDashboard();
  }catch(e){
    modelReady=false;
    setStatus("Reconnecting…","error","The local server may be restarting. Keep the launcher running.");
  }finally{heartbeatBusy=false;}
}
async function loadDashboard(){
  try{
    const d=await api("/api/dashboard");state.dashboard=d;
    $("stat-movies").textContent=num.format(d.movie_count);$("stat-genres").textContent=d.genre_count;
    $("stat-features").textContent=num.format(d.feature_count);$("stat-f1").textContent=fmt(d.metrics["Micro F1"],4);$("stat-test").textContent=num.format(d.test_count)+" test movies";
    const genre=$("genre-chart");clear(genre);const top=d.genres.slice(0,8);
    for(const g of top)bar(genre,title(g.genre),g.count,top[0].count,"",num.format(g.count));
    const decades=$("decade-chart");clear(decades);const max=Math.max(...d.decades.map(x=>x.count),1);
    for(const x of d.decades){const c=h("div","decade-col"),b=h("div","decade-bar");b.style.height=(x.count/max*78)+"%";b.title=x.decade+": "+num.format(x.count)+" movies";c.append(b,h("div","decade-label",x.decade));decades.append(c);}
    const grid=$("popular-grid");clear(grid);d.popular.forEach(m=>grid.append(movieCard(m)));
    const filter=$("genre-filter");d.genres.slice().sort((a,b)=>a.genre.localeCompare(b.genre)).forEach(g=>{const op=h("option","",title(g.genre));op.value=g.genre;filter.append(op);});
  }catch(e){$("genre-chart").textContent=e.message;}
}
const examples={
  "sci-fi":["A group of astronauts travels to a distant planet in the future, encountering alien life and fighting to save humanity from an approaching disaster.","space, astronaut, future, alien, survival"],
  crime:["A detective investigates a series of mysterious murders in a corrupt city and uncovers an organized crime conspiracy before another victim disappears.","detective, murder, police, investigation, crime"],
  romance:["Two childhood friends reunite years later in a small coastal town and struggle to choose between their careers and a second chance at love.","romance, relationship, love, friendship"],
  horror:["A family moves into an isolated house where strange supernatural events and a terrifying ghost threaten their lives.","haunted house, ghost, supernatural, fear"],
};
$("description").addEventListener("input",()=>{$("char-count").textContent=$("description").value.length+" / 6000";});
document.querySelectorAll("[data-example]").forEach(b=>b.addEventListener("click",()=>{const ex=examples[b.dataset.example];$("description").value=ex[0];$("keywords").value=ex[1];$("description").dispatchEvent(new Event("input"));}));
function table(parent,columns,rows){
  clear(parent);const header=h("thead"),tr=h("tr");
  for(const col of columns)tr.append(h("th",col.numeric?"num":"",col.label));header.append(tr);parent.append(header);
  const body=h("tbody");for(const row of rows){const r=h("tr");for(const c of columns){const v=row[c.key];const cell=h("td",c.numeric?"num":"",c.format?c.format(v):String(v??"—"));if(c.className)cell.classList.add(c.className(v));r.append(cell);}body.append(r);}parent.append(body);
}
$("predict-form").addEventListener("submit",async e=>{
  e.preventDefault();message("predict-error","");
  const description=$("description").value.trim(), keywords=$("keywords").value.trim();
  if(!description&&!keywords){message("predict-error","Enter a plot description or keywords.");return;}
  const btn=$("predict-btn");setBusy(btn,true,"");show($("predict-result"),false);show($("predict-empty"));
  try{
    const data=await api("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({description,keywords})});
    const rows=data.results, selected=rows.filter(r=>r.Predicted), container=$("prediction-tags");clear(container);
    $("prediction-total").textContent=selected.length;
    if(!selected.length)container.append(h("span","muted small","No label crossed its threshold."));
    else selected.forEach(r=>container.append(h("span","genre-tag predicted",title(r.Genre))));
    const chart=$("prediction-chart");clear(chart);
    rows.slice(0,8).forEach(r=>bar(chart,title(r.Genre),r.Probability,1,r.Predicted?"":"rejected",pct(r.Probability),r.Threshold));
    table($("prediction-table"),[
      {key:"Genre",label:"Genre",format:title},{key:"Probability",label:"Probability",numeric:true,format:pct},
      {key:"Threshold",label:"Threshold",numeric:true,format:pct},{key:"Predicted",label:"Decision",format:v=>v?"Selected":"Below",className:v=>v?"yes":"no"}
    ],rows);
    show($("predict-empty"),false);show($("predict-result"));
  }catch(err){message("predict-error",err.message);}finally{setBusy(btn,false,"Predict genres ↗");}
});
async function searchMovies(){
  const seq=++state.searchSeq, box=$("search-results");clear(box);box.append(h("div","search-info","Searching…"));
  const q=$("movie-search").value, genre=$("genre-filter").value;
  try{
    const results=await api("/api/search?"+new URLSearchParams({q,genre}));
    if(seq!==state.searchSeq)return;clear(box);
    if(!results.length){box.append(h("div","search-info","No matching titles."));return;}
    results.forEach(m=>{const b=h("button","search-option"+(state.selected?.id===m.id?" active":""));b.type="button";const label=h("div");
      label.append(h("strong","",m.name),h("small","",[m.release_year||"Unknown year",title((m.genre||"").split(",")[0])].filter(Boolean).join(" · ")));b.append(label,rating(m));b.addEventListener("click",()=>{chooseMovie(m);box.querySelectorAll(".active").forEach(x=>x.classList.remove("active"));b.classList.add("active");});box.append(b);
    });
  }catch(e){if(seq===state.searchSeq)box.textContent=e.message;}
}
function chooseMovie(movie){
  state.selected=movie;const chosen=$("selected-movie");clear(chosen);chosen.append(h("span","","Selected: "),h("strong","",movie.name),document.createTextNode(" · "+(movie.release_year||"Unknown year")));show(chosen);$("recommend-btn").disabled=false;message("recommend-error","");
}
$("movie-search").addEventListener("input",()=>{clearTimeout(state.qTimer);state.qTimer=setTimeout(searchMovies,220);});
$("genre-filter").addEventListener("change",searchMovies);
$("weight").addEventListener("input",()=>{$("weight-label").textContent=$("weight").value+"%";});
$("recommend-btn").addEventListener("click",async ()=>{
  if(!state.selected)return;const btn=$("recommend-btn");setBusy(btn,true,"");message("recommend-error","");
  const selected=state.selected;
  $("recommend-subtitle").textContent="Computing content similarity. First request can take a moment…";
  try{
    const data=await api("/api/recommend",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({movie_id:selected.id,top_n:Number($("result-count").value),similarity_weight:Number($("weight").value)/100})});
    const grid=$("recommend-results");clear(grid);data.results.forEach((m,i)=>grid.append(movieCard(m,true,i)));show($("recommend-empty"),!data.results.length);
    $("recommend-subtitle").textContent="Based on "+data.selected.name+" · genre, keywords, plot and Bayesian rating";
  }catch(e){message("recommend-error",e.message);$("recommend-subtitle").textContent="Try selecting another movie or check setup.";}
  finally{setBusy(btn,false,"Find similar movies →");}
});
async function loadEvaluation(){
  try{
    const d=await api("/api/evaluation");state.evaluated=true;const metrics=$("evaluation-metrics");clear(metrics);metrics.classList.add("evaluation");
    [["Micro F1","Overall label-level F1"],["Macro F1","Equal-weight genre mean"],["Micro Precision","Correct predicted labels"],["Micro Recall","Recovered true labels"],["Hamming Loss","Incorrect-label fraction"],["Subset Accuracy","Exact-set matches"]].forEach(([key,desc])=>{const a=h("article","metric");a.append(h("span","",key),h("strong","",fmt(d.metrics[key],4)),h("small","",desc));metrics.append(a);});
    const chart=$("evaluation-chart");clear(chart);d.report.slice().sort((a,b)=>b["f1-score"]-a["f1-score"]).forEach(x=>bar(chart,title(x.Genre),x["f1-score"],1,"",fmt(x["f1-score"],2)));
    const comparison=$("comparison-chart");clear(comparison);d.comparison.forEach(x=>{const group=h("div","comparison-group");group.append(h("div","comparison-name",x.Model));bar(group,"Micro F1",x["Micro F1"],1,"",fmt(x["Micro F1"],3));bar(group,"Macro F1",x["Macro F1"],1,"alt",fmt(x["Macro F1"],3));comparison.append(group);});
    table($("evaluation-table"),[{key:"Genre",label:"Genre",format:title},{key:"precision",label:"Precision",numeric:true,format:v=>fmt(v)},{key:"recall",label:"Recall",numeric:true,format:v=>fmt(v)},{key:"f1-score",label:"F1 score",numeric:true,format:v=>fmt(v)},{key:"support",label:"Support",numeric:true}],d.report);
    table($("errors-table"),[{key:"Genre",label:"Genre",format:title},{key:"True Positives",label:"True positives",numeric:true},{key:"False Positives",label:"False positives",numeric:true},{key:"False Negatives",label:"False negatives",numeric:true},{key:"Total Errors",label:"Total errors",numeric:true}],d.errors);
  }catch(e){$("evaluation-chart").textContent=e.message;}
}
navigate(location.hash.slice(1)||"overview");loadDashboard();health();setInterval(health,5000);
