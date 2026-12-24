/* Weather is shown as a shadow-only total candidate; it never changes production. */
let nflWeather=null;
async function loadNFLWeather(){
  try{
    const res=await fetch('nfl-weather-latest.json?t='+Date.now(),{cache:'no-store'});
    if(!res.ok)throw Error(res.status);
    const d=await res.json();
    if(d.production_modified!==false||!Array.isArray(d.games))throw Error('invalid shadow payload');
    nflWeather=d;
  }catch(e){nflWeather=null}
  const el=document.getElementById('weatherStatus');
  if(!el)return;
  const t=Date.parse(nflWeather?.generated_at_utc), age=Date.now()-t;
  if(!Number.isFinite(t)||age<0||age>3*60*60*1000){el.textContent='Weather shadow unavailable or stale; production forecast unchanged.';return}
  const v=nflWeather.validation?.holdout_all, m=Number.isFinite(v?.mae_delta)?v.mae_delta.toFixed(2):'—';
  const n=v?.n||0;
  el.textContent='Weather shadow · refreshed '+new Date(t).toLocaleString('en-US',{timeZone:'America/Chicago',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'})+' CT · held-out total MAE delta '+m+' points (n='+n+'). Not used for production picks.';
}
function nflWeatherHtml(game,sourceStamp,now){
  const d=nflWeather, age=now-Date.parse(d?.generated_at_utc);
  if(!d||!Number.isFinite(age)||age<0||age>3*60*60*1000||d.source_forecast_generated_at_utc!==sourceStamp||Date.parse(game.game_date_utc)<=now)return '';
  const row=d.games.find(x=>x.game_id===game.game_id&&x.game_date_utc===game.game_date_utc);
  if(!row)return '';
  const w=row.weather;
  const n=(v,unit)=>typeof v==='number'&&Number.isFinite(v)?v.toFixed(1)+unit:'—';
  let context=row.weather_status==='indoor'?'Indoor / confirmed closed roof':row.weather_status==='roof_unknown'?'Roof not confirmed; no weather adjustment':
      row.weather_status==='forecast'&&w?('Kickoff '+n(w.temp_f,'°F')+' · wind '+n(w.wind_mph,' mph')+' · four-hour gust peak '+n(w.gust_mph,' mph')+' · precipitation risk '+n(w.precipitation_probability_pct,'%')+' · rain '+n(w.rain_mm_4h,' mm')+' · snow '+n(w.snow_cm_4h,' cm')):'Outdoor forecast unavailable; no adjustment';
  // Every interpolated value above is fixed text or a validated number.
  return '<div class="context"><b>Weather · research only</b><br>'+context+'<br>Production total '+n(row.baseline_total,'')+' · shadow total '+n(row.shadow_total,'')+' · experimental only. Open-Meteo forecast; rain/snow/gusts displayed, not used in adjustment.</div>';
}
loadNFLWeather();
setInterval(loadNFLWeather,5*60*1000);
