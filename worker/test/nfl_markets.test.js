import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import { nflMarketEligible, overlayNflMarkets, readNflMarketSnapshot, nflBenchmarkDays, readEspnNflMarkets, overlayNflEspnMarkets } from "../src/nfl_markets.js";

const now=Date.parse("2026-12-20T02:10Z"), tip="2026-12-20T18:00:00Z", update="2026-12-20T02:05:00Z";
const game={away_team:"Cincinnati Bengals",home_team:"Carolina Panthers",home_abbr:"CAR",away_abbr:"CIN",
  game_date_utc:tip,status_state:"pre",predicted_total:41,model_market_total_edge:null};
const market=(key,values)=>({key,last_update:update,outcomes:values.map(([name,price,point])=>({name,price,point}))});
const event={sport_key:"americanfootball_nfl",home_team:game.home_team,away_team:game.away_team,
  commence_time:tip,bookmakers:[{key:"draftkings",markets:[
    market("h2h",[[game.home_team,-145],[game.away_team,125]]),
    market("spreads",[[game.home_team,-108,-2.5],[game.away_team,-112,2.5]]),
    market("totals",[["Over",-110,43.5],["Under",-110,43.5]])]}]};
const snap=(events)=>({fetchedAt:now,events});

test("exact matching attaches three markets without altering forecast or edges",()=>{
  assert.equal(nflMarketEligible([game],now),true);
  const [g]=overlayNflMarkets([game],snap([event]),now);
  const {nfl_pregame_benchmark:b,...original}=g;
  assert.deepEqual(original,game);
  assert.equal(b.markets.spreads.away_point,2.5);
  assert.equal(b.markets.totals.point,43.5);
  assert.equal(b.markets.h2h.home_price,-145);
  assert.equal(b.markets.h2h.updated_at_utc,"2026-12-20T02:05:00.000Z");
});
test("wrong kickoff, duplicate event, unnamed book, bad prices, and live games fail closed",()=>{
  for (const row of [[{...event,commence_time:"2026-12-20T19:00Z"}],[event,event],[{...event,bookmakers:[{...event.bookmakers[0],key:"other"}]}]]) {
    assert.deepEqual(overlayNflMarkets([game],snap(row),now),[game]);
  }
  const bad=structuredClone(event);
  bad.bookmakers[0].markets[0].outcomes[1].price=null;
  bad.bookmakers[0].markets[1].outcomes[1].point=3;
  bad.bookmakers[0].markets[2].last_update="2026-12-20T01:30Z";
  assert.deepEqual(overlayNflMarkets([game],snap([bad]),now),[game]);
  const live={...game,live_state:"in"};
  assert.deepEqual(overlayNflMarkets([live],snap([event]),now),[live]);
  assert.deepEqual(overlayNflMarkets([game],snap([event]),Date.parse(tip)),[game]);
});
test("shared cache, reserve, and missing API key avoid extra upstream calls",async()=>{
  const records=new Map(), storage={get:k=>records.get(k),put:(k,v)=>records.set(k,v)};
  let count=0;
  const fetcher=async uri=>{
    count++;
    assert.equal(new URL(uri).searchParams.get("bookmakers"),"draftkings");
    assert.equal(new URL(uri).searchParams.get("markets"),"h2h,spreads,totals");
    return Response.json([event],{headers:{"x-requests-remaining":String(count===2?100:110)}});
  };
  assert.equal((await readNflMarketSnapshot(storage,"",{now,fetcher})).status,"unconfigured");
  assert.equal((await readNflMarketSnapshot(storage,"token",{now,fetcher})).status,"checked");
  await readNflMarketSnapshot(storage,"token",{now:now+60_000,fetcher});
  await readNflMarketSnapshot(storage,"token",{now:now+10*60_000,fetcher});
  await readNflMarketSnapshot(storage,"token",{now:now+25*60_000,fetcher});
  assert.equal(count,2);
});
test("NFL page renders lines and update label, suppresses stale or in-game prices",()=>{
  const page=readFileSync(new URL("../../docs/nfl.html",import.meta.url),"utf8");
  const script=page.match(/<script>\s*([\s\S]+)<\/script>/)[1].replace("load();setInterval(load,15000);","");
  const context=vm.createContext({g:overlayNflMarkets([game],snap([event]),now)[0],now,modelRead:()=>""});
  vm.runInContext(script,context);
  const html=vm.runInContext("card(g,nflQuote(g,now),now)",context);
  assert.match(html,/Spread CIN \+2.5 \(-112\) \/ CAR -2.5 \(-108\)/);
  assert.match(html,/Oldest shown market update/);
  assert.doesNotMatch(html,/model edge/);
  assert.equal(vm.runInContext("nflQuote(g,now+31*60*1000)",context),null);
  assert.equal(vm.runInContext("nflQuote({...g,live_state:'in'},now)",context),null);
});

test("board route still serves predictions when the odds feed fails",async t=>{
  const {default: worker}=await import("../src/stateful_index.js");
  const future=new Date(Date.now()+3_600_000).toISOString();
  const predictions={season:2026,week:15,games:[{...game,game_date_utc:future,game_id:"2026_15_CIN_CAR"}]};
  t.mock.method(globalThis,"fetch",async url=>{
    if(String(url).includes("/docs/nfl-latest.json"))return Response.json(predictions);
    if(String(url).includes("nflverse"))return new Response("game_id,season\n");
    throw new Error("unexpected network request");
  });
  const env={LIVE_SNAPSHOT:{idFromName:()=>1,get:()=>({fetch:async()=>new Response("",{status:503})})}};
  const r=await worker.fetch(new Request("https://example.test/api/nfl?pregame_odds=1"),env,{});
  assert.equal(r.status,200);
  const b=await r.json();
  assert.equal(b.cloudflare_delivery,"nfl-live-overlay");
  assert.equal(b.nfl_pregame_odds_status,"unavailable");
  assert.equal(b.games[0].predicted_total,41);
});


const espnFixture = () => ({fetchedAt:now,events:[{id:"123",date:tip,status:{type:{state:"pre",name:"STATUS_SCHEDULED",completed:false}},
  competitions:[{date:tip,competitors:[
    {homeAway:"home",team:{displayName:game.home_team}},{homeAway:"away",team:{displayName:game.away_team}}
  ],odds:[{provider:{id:"100",name:"DraftKings"},
    moneyline:{away:{close:{odds:"+125"}},home:{close:{odds:"-145"}}},
    pointSpread:{away:{close:{line:"+2.5",odds:"-112"}},home:{close:{line:"-2.5",odds:"-108"}}},
    total:{over:{close:{line:"o43.5",odds:"-110"}},under:{close:{line:"u43.5",odds:"-110"}}}
  }]}]}]});
test("ESPN fallback quotes require exact pregame match and never claim book time",()=>{
  const snap=espnFixture(), fromEspn=overlayNflEspnMarkets([game],{"20261220":snap},now)[0];
  assert.deepEqual(nflBenchmarkDays([game],now),["20261220"]);
  const {nfl_pregame_benchmark:b,...original}=fromEspn;
  assert.deepEqual(original,game);
  assert.equal(b.markets.h2h.home_price,-145);
  assert.equal(b.markets.spreads.away_point,2.5);
  assert.equal(b.markets.totals.point,43.5);
  assert.equal(b.timestamp_kind,"feed_retrieval");
  assert.equal(b.book_quote_time_verified,false);
  assert.equal(b.markets.h2h.updated_at_utc,undefined);
  assert.deepEqual(overlayNflEspnMarkets([game],{"20261220":snap},now+31*60_000),[game]);
  assert.deepEqual(overlayNflEspnMarkets([game],{"20261220":snap},Date.parse(tip)),[game]);
  const primary={...game,nfl_pregame_benchmark:{source:"The Odds API"}};
  assert.deepEqual(overlayNflEspnMarkets([primary],{"20261220":snap},now),[primary]);
  snap.events.push(snap.events[0]);
  assert.deepEqual(overlayNflEspnMarkets([game],{"20261220":snap},now),[game]);
});
test("ESPN day snapshots back off and retain only the true capture timestamp",async()=>{
  const records=new Map(), storage={get:k=>records.get(k),put:(k,v)=>records.set(k,v)};
  let count=0;
  const fetcher=async()=>++count===1 ? Response.json({events:espnFixture().events}) : new Response("",{status:502});
  const first=await readEspnNflMarkets(storage,"20261220",{now,fetcher});
  const cached=await readEspnNflMarkets(storage,"20261220",{now:now+60_000,fetcher});
  const failedRefresh=await readEspnNflMarkets(storage,"20261220",{now:now+6*60_000,fetcher});
  assert.equal(count,2);
  assert.equal(first.fetchedAt,now);
  assert.deepEqual(cached,first);
  assert.deepEqual(failedRefresh,first);
});
