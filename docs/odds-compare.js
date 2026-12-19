(function(root){
"use strict";
const num=v=>v==null || String(v).trim()==="" || !Number.isFinite(Number(v)) ? null : Number(v);
const price=v=>{const n=num(v);return Number.isSafeInteger(n)&&Math.abs(n)>=100?n:null};
const positive=v=>{const n=num(v);return n!==null&&n>0?n:null};
const prob=v=>{const n=num(v);return n!==null&&n>0&&n<1?n:null};
const breakEven=v=>{const n=price(v);return n===null?null:n>0?100/(n+100):-n/(100-n)};
const decimal=v=>v>0?1+v/100:1-100/v;
const fair=p=>p>=.5?Math.round(-100*p/(1-p)):Math.round(100*(1-p)/p);
const sameScope=(a,b)=>["game","phase","segment","market","side","rules"].every(k=>a[k]&&a[k]===b[k]);
const epoch=v=>typeof v==="number"?v:Date.parse(v||"");
function gradeQuote(q,scope,now){
 if(!sameScope(q,scope))return "Mismatched market";
 if(!String(q.book||"").trim()||price(q.price)===null) return "Unavailable";
 if(q.market==="spread"&&num(q.line)===null || q.market==="total"&&positive(q.line)===null) return "Unavailable";
 if(q.phase==="live"&&!String(q.gameState||"").trim())return "Game state unavailable";
 const dt=now-epoch(q.observedAt);
 if(!Number.isFinite(dt)||dt<0)return "Time unavailable";
 if(dt>(q.phase==="live"?90000:600000))return "Stale";
 return "Manually observed";
}
function compare(a,b){
 if(!sameScope(a,b))return "Different market scope";
 if(a.market!=="ml"&&num(a.line)!==num(b.line)){
  const diff=num(a.line)-num(b.line);
  const betterLine=(a.market==="total"&&a.side==="over"?diff<0:diff>0)?a:b;
  const betterPrice=decimal(a.price)===decimal(b.price)?null:decimal(a.price)>decimal(b.price)?a:b;
  return !betterPrice||betterLine===betterPrice?betterLine.book+" has the better line"+(betterPrice?" and price.":"."):"Different lines and prices. No clear winner without a scoring distribution.";
 }
 return decimal(a.price)===decimal(b.price)?"Same line and price.":(decimal(a.price)>decimal(b.price)?a.book:b.book)+" has the better price at the same line.";
}
function modelCheck(payload,g,q,now){
 const tip=epoch(g.date||g.game_date_utc), issued=epoch(payload.generated_at_utc);
 if(q.phase!=="pregame"||q.segment!=="full")return {label:"Pass on a model call: no matching live or period forecast."};
 if(g.manual===true)return {label:"Manual matchup: prices only. No model forecast."};
 if(q.game!==String(g.game_id)||g.decision_eligible===false||String(g.status||"").toLowerCase()!=="scheduled"||!Number.isFinite(issued)||!Number.isFinite(tip)||tip<=now||issued>now||issued>=tip)return {label:"Pass: no eligible pre-tip forecast."};
 if(now-issued>8*3600000)return {label:"Pass: forecast is more than 8 hours old."};
 if(q.market==="ml"){
  const p=prob(q.side==="home"?g.home_win_probability:g.away_win_probability), BE=breakEven(q.price);
  if(p===null||BE===null)return {label:"Pass: win probability or price unavailable."};
  return {label:p<=BE?"Pass: the price requires a higher win rate than the model estimates.":"Price beats the raw model break-even estimate. Comparison only; no validated promotion threshold.",BE,p,fair:Math.abs(fair(p))===100?100:fair(p)};
 }
 const projection=num(q.market==="total"?g.predicted_total:g.predicted_margin);
 if(projection===null)return {label:"Pass: projection unavailable."};
 const line=q.market==="total"?projection:(q.side==="home"?-projection:projection);
 return {line,label:"Point comparison only. Pass on a model call: no calibrated cover/total probability for this price."};
}
root.SportsOdds={num,price,fair,breakEven,gradeQuote,compare,modelCheck};
})(globalThis);