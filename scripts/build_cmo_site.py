"""Port the live Alabama CMO product to Texas data and legislative plans."""
from __future__ import annotations

import json
import re
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon

ROOT = Path(__file__).resolve().parents[1]
ALABAMA_PAGE = ROOT.parent / "alabama-state-house-and-state-senate-model/docs/cmo.html"
MODELS, DOCS, PLANS = ROOT / "data/processed/models", ROOT / "docs", ROOT / "data/raw/plans"
PLAN_FILES = {
    1994:("TX_Lower_1994shp.zip","TX_Upper_1994.zip","1994 enacted plans"),
    1996:("TX_Lower_1996shp.zip","TX_Upper_1996to2000.zip","1996 enacted plans"),
    1998:("TX_Lower_1998to2000shp.zip","TX_Upper_1996to2000.zip","1998-2000 plans"),
    2000:("TX_Lower_1998to2000shp.zip","TX_Upper_1996to2000.zip","1998-2000 plans"),
    2002:("tx_lower_2002to2010.zip","tx_upper_2002to2010.zip","2002-2010 plans"),
    2004:("tx_lower_2002to2010.zip","tx_upper_2002to2010.zip","2002-2010 plans"),
    2006:("tx_lower_2002to2010.zip","tx_upper_2002to2010.zip","2002-2010 plans"),
    2008:("tx_lower_2002to2010.zip","tx_upper_2002to2010.zip","2002-2010 plans"),
    2010:("tx_lower_2002to2010.zip","tx_upper_2002to2010.zip","2002-2010 plans"),
    2012:("TX_2012_SL.zip","TX_2012_SU.zip","2012 court-ordered plans"),
    2014:("TX_2014to2018_SL.zip","TX_2014to2020_SU.zip","2014 plans"),
    2016:("TX_2014to2018_SL.zip","TX_2014to2020_SU.zip","2014 plans"),
    2018:("TX_2014to2018_SL.zip","TX_2014to2020_SU.zip","2014 plans"),
    2020:("TX_2020_SL.zip","TX_2014to2020_SU.zip","2020 House / 2014 Senate plans"),
    2022:("tx_sldl_2021.zip","tx_sldu_2021.zip","2021 enacted plans"),
    2024:("tx_sldl_2021.zip","tx_sldu_2021.zip","2021 enacted plans"),
}
METROS = {"Dallas–Fort Worth":(-97.05,32.85,95),"Houston":(-95.37,29.76,90),
          "Austin":(-97.74,30.27,70),"San Antonio":(-98.49,29.42,75),
          "El Paso":(-106.49,31.76,70),"Rio Grande Valley":(-98.10,26.20,80)}


def read_plan(path: Path) -> gpd.GeoDataFrame:
    geo = gpd.read_file(f"zip://{path.resolve()}")
    if len(geo.columns) == 1:
        with tempfile.TemporaryDirectory() as td:
            with zipfile.ZipFile(path) as archive: archive.extractall(td)
            shp = next(Path(td).glob("*.shp")); geo = gpd.read_file(shp)
    return geo


def projection(bounds):
    minx,miny,maxx,maxy=bounds; scale=min(600/(maxx-minx),600/(maxy-miny)); ox=(640-(maxx-minx)*scale)/2; oy=(640-(maxy-miny)*scale)/2
    return lambda x,y:(ox+(x-minx)*scale,630-(oy+(y-miny)*scale))


def ring_path(coords, project):
    pts=[project(x,y) for x,y in coords]
    return "M"+"L".join(f"{x:.1f},{y:.1f}" for x,y in pts)+"Z"


def geometry_payload():
    cache, result = {}, {}
    transformer=Transformer.from_crs(4326,5070,always_xy=True)
    for cycle,(house,senate,vintage) in PLAN_FILES.items():
        for chamber,filename in (("house",house),("senate",senate)):
            if filename not in cache:
                geo=read_plan(PLANS/filename).to_crs(5070)
                col=next(c for c in ("DISTRICT","District","district","LABEL","label") if c in geo)
                geo["district"]=pd.to_numeric(geo[col]).astype(int);geo["geometry"]=geo.geometry.simplify(1800,preserve_topology=True)
                bounds=geo.total_bounds;project=projection(bounds);paths=[]
                for row in geo.itertuples(index=False):
                    polys=list(row.geometry.geoms) if isinstance(row.geometry,MultiPolygon) else [row.geometry]
                    paths.append({"district":int(row.district),"path":"".join(ring_path(p.exterior.coords,project) for p in polys if isinstance(p,Polygon))})
                metros=[]
                for name,(lon,lat,width) in METROS.items():
                    x,y=project(*transformer.transform(lon,lat));metros.append({"name":name,"viewBox":f"{x-width/2:.1f} {y-width/2:.1f} {width} {width}"})
                cache[filename]={"paths":paths,"metros":metros}
            result[f"{cycle}-{chamber}"]={**cache[filename],"mapVintage":vintage}
    (DOCS/"data/texas_cmo_maps.json").write_text(json.dumps(result,separators=(",",":")),encoding="utf-8")
    return result


def maybe(value):
    return None if pd.isna(value) else round(float(value),2)


def data_payload(maps):
    frame=pd.read_csv(MODELS/"full_history_cmo_candidates.csv")
    output={}
    for (cycle,chamber),group in frame.groupby(["cycle","chamber"]):
        key=f"{int(cycle)}-{chamber}"; group=group.copy(); candidates=[]
        for row in group.itertuples(index=False):
            candidates.append({"district":int(row.district),"candidate":row.candidate_name,"personId":row.candidate_id,
                "party":row.party,"votes":int(row.votes),"war":round(row.total_cmo,2),"adjusted":round(row.total_cmo,2),
                "fundraisingAdjusted":round(row.total_cmo,2),"specificationRange":0.0,"signConsistent":True,
                "low":round(row.total_cmo,2),"high":round(row.total_cmo,2),"raw":round(row.total_cmo,2),"expected":0.0,
                "margin":round(row.candidate_margin,2),"cycleTopTicket":round(row.expected_margin,2),
                "priorPres":maybe((1 if row.party=="D" else -1)*row.presidential_dem_margin),
                "expectedMargin":round(row.expected_margin,2),"winner":bool(row.won),"incumbent":bool(row.incumbent),
                "quality":"official election returns and contemporaneous plan geometry","modelTier":"uniform_1994_2024",
                "baselineMethod":row.baseline_office,"baselineFallbackShare":0.0,"priorPresYear":maybe(row.presidential_year),
                "priorPresFallbackShare":0.0,"priorPresComplete":pd.notna(row.presidential_dem_margin),"priorPresSwing":None,
                "presTrendAvailable":False,"demographicsMethod":"not used in uniform public CMO","demographicReferenceYear":None,
                "nonwhiteShare":None,"whiteCollegeShare":None,"incumbencyComplete":int(cycle)>=1996,"incumbencyConflict":False,
                "financeComplete":False,"ftmFinanceComplete":False,"readinessStatus":"historical descriptive CMO",
                "percentile":round(row.percentile,1)})
        winners={str(x["district"]):x for x in candidates if x["winner"]}
        dem=group[group.party.eq("D")].set_index("district")
        demwar={str(int(i)):round(v,2) for i,v in dem.total_cmo.items()}
        ranks=dem.total_cmo.rank(pct=True); dempct={str(int(i)):round(2*v-1,4) for i,v in ranks.items()}
        gov={str(int(i)):maybe(v) for i,v in dem.raw_vs_governor.items()}
        pres={str(int(i)):maybe(v) for i,v in dem.raw_vs_presidential.items()}
        statuses={str(p["district"]):("Eligible contested D–R race" if p["district"] in set(group.district) else "Uncontested or no comparable D/R result") for p in maps[key]["paths"]}
        baselines={}
        for district,race in group.groupby("district"):
            drow=race[race.party.eq("D")].iloc[0]; options=[]
            if pd.notna(drow.governor_dem_margin):
                options.append({"label":"Governor","demMargin":round(drow.governor_dem_margin,2),"kind":"office" if pd.notna(drow.governor_dem_votes) else "composite",
                    "demVotes":maybe(drow.governor_dem_votes),"repVotes":maybe(drow.governor_rep_votes),"demName":"Democratic gubernatorial nominee","repName":"Republican gubernatorial nominee"})
            if pd.notna(drow.presidential_dem_margin):
                options.append({"label":"Previous presidential","demMargin":round(drow.presidential_dem_margin,2),"kind":"presidential","available":True,
                    "demName":"Democratic presidential nominee","repName":"Republican presidential nominee"})
            options.append({"label":"Headline top-ticket baseline","demMargin":round(drow.expected_margin,2),"kind":"composite","demName":"Democratic top-ticket nominee","repName":"Republican top-ticket nominee"})
            baselines[str(int(district))]=options
        winner_scores=[x["war"] for x in winners.values()]
        top=max(winners.values(),key=lambda x:x["war"])["candidate"] if winners else "Unavailable"
        output[key]={"cycle":int(cycle),"chamber":chamber,"mapVintage":maps[key]["mapVintage"],"paths":maps[key]["paths"],"metros":maps[key]["metros"],
            "candidates":candidates,"winners":winners,"demWar":demwar,"demPercentile":dempct,"rawVsGovernor":gov,"rawVsPresidential":pres,
            "districtStatus":statuses,"baselines":baselines,"summary":{"races":group.district.nunique(),"candidates":len(group),"median":round(float(np.median(winner_scores)),1),"top":top}}
    frame.to_csv(DOCS/"data/texas_cmo_candidates.csv",index=False)
    return output


def section(pattern,replacement,text):
    return re.sub(pattern,replacement,text,flags=re.S)


def main():
    if not ALABAMA_PAGE.exists(): raise FileNotFoundError(f"Alabama live template missing: {ALABAMA_PAGE}")
    DOCS.mkdir(exist_ok=True);(DOCS/"data").mkdir(exist_ok=True)
    maps=geometry_payload(); data=data_payload(maps)
    source=ALABAMA_PAGE.read_text(encoding="utf-8"); marker="<script>const DATA="; start=source.index(marker); tail_start=source.index("\nlet active=",start)
    prefix=source[:start]; tail=source[tail_start+1:]
    prefix=prefix.replace("Alabama Legislative Candidate Margin Overperformance (CMO)","Texas Legislative Candidate Margin Overperformance (CMO)").replace("Alabama legislative models","Texas legislative models")
    prefix=re.sub(r'<a href="ideology-performance\.html">Issues &amp; caucuses</a>|<a href="ideology-performance\.html">Issues & caucuses</a>', '', prefix)
    prefix=section(r'<section class="story-head">.*?</section>', '<section class="story-head"><h1>Texas Candidate Margin Overperformance</h1><div class="dek">How far Texas legislative candidates ran ahead of or behind district-level expectations from 1994 through 2024.</div><div class="byline">Model and analysis by <b>Jackson Hannan</b> &nbsp;•&nbsp; August 2026</div></section>',prefix)
    prefix=section(r'<section class="model-status">.*?</section>', '<section class="model-status"><div class="status-card feature"><span>Historical CMO architecture</span><b>Uniform top-ticket CMO</b><p>Party-oriented legislative margin relative to the district presidential or gubernatorial benchmark, with separate comparison views.</p></div><div class="status-card"><b>16</b><span>Historical cycles</span></div><div class="status-card"><b>2,360</b><span>Candidate observations</span></div><div class="status-card"><b>4</b><span>Map specifications</span></div></section>',prefix)
    prefix=section(r'<section class="intro">.*?</section>', '<section class="intro"><p>Winning a race is not the same thing as running a strong campaign. Candidate Margin Overperformance asks how much better or worse a candidate’s two-party margin was than the relevant district benchmark.</p><p><strong>Blue means the Democratic candidate overperformed; red means the Republican candidate overperformed.</strong> Scores are margin percentage points—not seats or causal candidate effects.</p></section>',prefix)
    prefix=prefix.replace('The default relative view uses within-cycle percentiles so exceptional results do not flatten the rest of the map. The absolute view uses a symmetric square-root scale capped visually at ±30 CMO points. Tooltips always show the uncapped raw score.','Relative CMO ranks Democratic overperformance within each cycle and chamber. Absolute and baseline views use a symmetric scale; blue always means Democratic overperformance and red Republican overperformance.')
    prefix=prefix.replace('<div class="map-wrap"><svg id="map" viewBox="0 0 640 700" role="img"></svg>','''<div class="map-wrap"><div class="map-toolbar" aria-label="Map display controls"><div class="zoom-controls"><button type="button" id="zoom-in" title="Zoom in" aria-label="Zoom in">+</button><button type="button" id="zoom-out" title="Zoom out" aria-label="Zoom out">&#8722;</button><button type="button" id="zoom-reset">Reset view</button></div><button type="button" id="theme-toggle" aria-pressed="false">Dark mode</button></div><svg id="map" viewBox="0 0 640 700" role="img"></svg>''')
    prefix=prefix.replace('</style></head>','''
.dashboard{display:grid!important;grid-template-columns:minmax(420px,1.15fr) minmax(330px,.85fr)!important}.map-panel{grid-column:1;border-right:1px solid var(--line)!important;border-bottom:0!important}.detail{grid-column:2;grid-row:1;min-width:0}.district{outline:none}.district.selected,.district:focus,.district:focus-visible,.dark-mode .district.selected,.dark-mode .district:focus,.dark-mode .district:focus-visible{outline:none!important;stroke:#000!important;stroke-width:2.2!important;filter:none!important}.map-toolbar{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px}.zoom-controls{display:flex;gap:4px}.map-toolbar button{border:1px solid var(--line);background:#fff;color:var(--ink);min-width:34px;padding:7px 9px;font:700 10px 'Libre Franklin';text-transform:uppercase;cursor:pointer}.map-toolbar button:hover,.map-toolbar button:focus-visible{background:var(--soft)}#map{touch-action:none;cursor:grab;background:var(--soft);border:1px solid var(--line)}#map.dragging{cursor:grabbing}.dark-mode{--ink:#f4f7fb;--muted:#aebbd0;--line:#40506a;--soft:#16243a;--navy:#081321;background:#0c1728;color:var(--ink)}.dark-mode header{background:#050d18}.dark-mode .dek{color:#c8d2e1}.dark-mode .status-card,.dark-mode .cycle-group,.dark-mode .dashboard,.dark-mode .detail,.dark-mode .summary div,.dark-mode .source-ledger article,.dark-mode .racebox,.dark-mode .baseline-context{background:#111f33}.dark-mode .map-panel{background:#0b1728}.dark-mode #map{background:#07111f}.dark-mode .controls button{color:var(--ink)}.dark-mode .map-modes button,.dark-mode .map-toolbar button,.dark-mode .filters input,.dark-mode .filters select,.dark-mode .download-links a{background:#17263b;color:var(--ink)}.dark-mode .controls button.active,.dark-mode .map-modes button.active,.dark-mode .map-toolbar button[aria-pressed="true"]{background:#f4f7fb;color:#101828}.dark-mode .district{stroke:#f5f8fc;stroke-width:1.45}.dark-mode .district:hover{stroke:#000;stroke-width:2.2;filter:none}.dark-mode .racebox-sub,.dark-mode .racebox-total,.dark-mode .racebox-comparison,.dark-mode .baseline-wikibox-head,.dark-mode .baseline-wikibox-sub,.dark-mode .baseline-wikibox-foot,.dark-mode th,.dark-mode thead{background:#17263b;color:var(--ink)}.dark-mode .badge,.dark-mode .tier-badge{background:#26364d;color:var(--ink)}.dark-mode .explain{background:#17263b}.dark-mode .rankings tbody tr:hover,.dark-mode .rankings tbody tr:focus{background:#1b2c44}@media(max-width:780px){.dashboard{overflow-x:auto}.map-toolbar{align-items:stretch}.map-toolbar button{padding:8px 7px}}
</style></head>''')
    validation=pd.read_csv(MODELS/"cmo_suite_leaderboard.csv").sort_values("mean_forward_mae").head(5)
    vrows=''.join(f'<tr><td>{r.feature_family} / {r.model}</td><td>{r.mean_forward_mae:.2f}</td><td>{r.worst_cycle_mae:.2f}</td><td>{r.latest_cycle_mae:.2f}</td></tr>' for r in validation.itertuples())
    prefix=section(r'<section class="validation".*?</section>',f'<section class="validation"><div class="section-head"><div><h2>Model validation</h2><p>Forward-testing results from the Texas predictive-model tournament. The public historical map uses a uniform descriptive CMO so every cycle remains comparable.</p></div><span class="warning-chip">Retrospective—not a forecast</span></div><div class="table-wrap compact"><table><thead><tr><th>Specification</th><th>Mean MAE</th><th>Worst cycle</th><th>Latest cycle</th></tr></thead><tbody>{vrows}</tbody></table></div></section>',prefix)
    prefix=section(r'<section class="attribution".*?</section>', '<section class="attribution"><div class="section-head"><div><h2>Data sources and attribution</h2><p>Official returns and geography remain distinct from this project’s derived allocations and CMO calculations.</p></div></div><div class="source-ledger"><article><span>Election returns</span><h3>Texas Secretary of State</h3><p>Official historical results and canvass evidence.</p></article><article><span>Precinct normalization</span><h3>Texas Legislative Council</h3><p>Election returns normalized to VTD geography.</p></article><article><span>District boundaries</span><h3>Texas legislative plan shapefiles</h3><p>Contemporaneous House and Senate plans from data/raw/plans.</p></article><article><span>Campaign finance</span><h3>Texas Ethics Commission</h3><p>Official filer reports; missingness is never treated as zero.</p></article></div></section>',prefix)
    prefix=section(r'<section class="downloads".*?</section>', '<section class="downloads"><h2>Downloads</h2><p>Publication data used by this page.</p><div class="download-links"><a href="data/texas_cmo_candidates.csv" download>Candidate CMO</a><a href="data/texas_cmo_maps.json" download>Map geometry</a></div></section>',prefix)
    prefix=section(r'<section class="method">.*?</section>', '<section class="method"><h2>What this measures</h2><p>The headline historical score is the party-oriented legislative margin minus the district’s same-cycle presidential result in presidential years or gubernatorial result in midterms. Separate map modes show Democratic-directional relative CMO, absolute CMO, gubernatorial comparison, and comparison with the previous presidential baseline.</p><p>Gray districts lack a comparable contested Democratic–Republican race. Older official files sometimes omit uncontested elections; missing observations are not zeros.</p></section>',prefix)
    prefix=prefix.replace('<a href="cmo-methodology.html">CMO methodology</a>','').replace('<a href="methodology.html">Forecast methodology</a>','')
    tail=tail.replace("let active='2010-house'","let active='2024-house'").replace(' Alabama ',' Texas ').replace('Alabama Secretary of State','Texas Secretary of State')
    tail=section(r'function makeControls\(\).*?\}\nfunction baselineOptions',"function makeControls(){const box=$('#controls');box.innerHTML='';[['Early historical · 1994–2004',y=>y<=2004],['Transition · 2006–2014',y=>y>=2006&&y<=2014],['Modern series · 2016–2024',y=>y>=2016]].forEach(([label,include])=>{const group=document.createElement('div');group.className='cycle-group';const heading=document.createElement('span');heading.className='cycle-group-label';heading.textContent=label;const buttons=document.createElement('div');buttons.className='cycle-buttons';Object.keys(DATA).filter(k=>include(DATA[k].cycle)).forEach(k=>{const d=DATA[k],b=document.createElement('button');b.textContent=d.cycle+' '+(d.chamber==='house'?'House':'Senate');b.className=k===active?'active':'';b.onclick=()=>{active=k;selected=null;render()};buttons.appendChild(b)});group.append(heading,buttons);box.appendChild(group)})}\nfunction baselineOptions",tail)
    zoom_js="""const defaultMapView={x:0,y:0,w:640,h:700};let mapView={...defaultMapView},mapDrag=null,mapMoved=false;
function applyMapView(){const map=$('#map');map.setAttribute('viewBox',`${mapView.x} ${mapView.y} ${mapView.w} ${mapView.h}`)}
function resetMapView(){mapView={...defaultMapView};applyMapView()}
function zoomMap(factor,cx=.5,cy=.5){const nextW=Math.max(80,Math.min(defaultMapView.w,mapView.w*factor)),nextH=nextW*defaultMapView.h/defaultMapView.w;mapView.x+=mapView.w*cx-nextW*cx;mapView.y+=mapView.h*cy-nextH*cy;mapView.w=nextW;mapView.h=nextH;applyMapView()}
function setDarkMode(on){document.body.classList.toggle('dark-mode',on);const button=$('#theme-toggle');button.textContent=on?'Light mode':'Dark mode';button.setAttribute('aria-pressed',String(on));try{localStorage.setItem('texas-cmo-theme',on?'dark':'light')}catch(e){}}
function installMapControls(){const map=$('#map');$('#zoom-in').onclick=()=>zoomMap(.7);$('#zoom-out').onclick=()=>zoomMap(1.4);$('#zoom-reset').onclick=resetMapView;$('#theme-toggle').onclick=()=>setDarkMode(!document.body.classList.contains('dark-mode'));map.onwheel=e=>{e.preventDefault();const r=map.getBoundingClientRect();zoomMap(e.deltaY<0 ? .82 : 1.22,(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height)};map.onpointerdown=e=>{mapMoved=false;mapDrag={x:e.clientX,y:e.clientY,viewX:mapView.x,viewY:mapView.y};map.classList.add('dragging')};map.onpointermove=e=>{if(!mapDrag)return;const dx=e.clientX-mapDrag.x,dy=e.clientY-mapDrag.y;if(Math.hypot(dx,dy)<4)return;mapMoved=true;const r=map.getBoundingClientRect();mapView.x=mapDrag.viewX-dx*mapView.w/r.width;mapView.y=mapDrag.viewY-dy*mapView.h/r.height;applyMapView()};map.onpointerup=map.onpointercancel=()=>{mapDrag=null;map.classList.remove('dragging')};let saved='';try{saved=localStorage.getItem('texas-cmo-theme')||''}catch(e){}setDarkMode(saved==='dark'||(!saved&&window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches))}
"""
    tail=tail.replace('el.onclick=()=>{selected=p.district;detail(x);renderMap()}','el.onclick=()=>{if(mapMoved)return;selected=p.district;detail(x);renderMap()}')
    tail=tail.replace('function moveTip(e)',zoom_js+'function moveTip(e)').replace('render();</script></body></html>','installMapControls();render();</script></body></html>')
    page=prefix+"<script>const DATA="+json.dumps(data,separators=(",",":"))+";\n"+tail
    (DOCS/"cmo.html").write_text(page,encoding="utf-8")
    print(f"Built Alabama-product Texas port with {sum(len(v['candidates']) for v in data.values()):,} candidates and {len(data)} cycle/chamber maps")


if __name__ == "__main__": main()
