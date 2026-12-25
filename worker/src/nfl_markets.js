// Read-only DraftKings benchmark. Never feeds predictions or strategy.
const ODDS_URL = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds/";
const MIN = 60000;
const FRESH = 30 * MIN;
const CACHE = 10 * MIN;
const DAY_LIMIT = 8;
const RESERVE = 100; // Protect other sports that use the same key.
const objectKey = "nfl-market-cache-v1";
const num = x => typeof x === "number" && Number.isFinite(x);
const price = x => num(x) && Number.isInteger(x) && Math.abs(x) >= 100 && Math.abs(x) <= 100000;
const half = x => num(x) && Number.isInteger(x * 2);
const name = x => typeof x === "string" ? x.trim().toLowerCase().replace(/\s+/g, " ") : "";
const kickoff = x => typeof x === "string" ? Date.parse(x) : NaN;
const fresh = (t, now) => t <= now && now - t <= FRESH;
const pre = (g, now) => (g.live_state || g.status_state || "pre") === "pre" && kickoff(g.game_date_utc) > now;

export function nflMarketEligible(games, now = Date.now()) {
  return games.some(g => pre(g, now) && kickoff(g.game_date_utc) <= now + 36 * 60 * MIN);
}

function marketQuotes(m, away, home, now) {
  const types = { h2h: [away, home], spreads: [away, home], totals: ["over", "under"] };
  const sides = types[m?.key];
  const updated = kickoff(m?.last_update);
  if (!sides || !fresh(updated, now) || !Array.isArray(m.outcomes) || m.outcomes.length !== 2) return null;
  const [a, b] = sides.map(side => m.outcomes.find(x => name(x?.name) === side));
  if (!price(a?.price) || !price(b?.price)) return null;
  let values = { away_price:a.price, home_price:b.price };
  if (m.key === "spreads") {
    if (!half(a.point) || !half(b.point) || a.point !== -b.point || Math.abs(a.point) > 75) return null;
    values = { ...values, away_point:a.point, home_point:b.point };
  }
  if (m.key === "totals") {
    if (!half(a.point) || a.point !== b.point || a.point <= 0 || a.point > 200) return null;
    values = { point:a.point, over_price:a.price, under_price:b.price };
  }
  return { ...values, updated_at_utc:new Date(updated).toISOString() };
}

export function overlayNflMarkets(games, snapshot, now = Date.now()) {
  if (!fresh(snapshot?.fetchedAt, now) || !Array.isArray(snapshot.events)) return games;
  return games.map(g => {
    if (!pre(g, now)) return g; // Never treat in-game quotes as pregame.
    const away = name(g.away_team), home = name(g.home_team), tip = kickoff(g.game_date_utc);
    const matches = snapshot.events.filter(e => e?.sport_key === "americanfootball_nfl" &&
      name(e.away_team) === away && name(e.home_team) === home && kickoff(e.commence_time) === tip);
    if (!away || !home || away === home || matches.length !== 1) return g;
    const books = Array.isArray(matches[0].bookmakers) ? matches[0].bookmakers.filter(b => b?.key === "draftkings") : [];
    if (books.length !== 1 || !Array.isArray(books[0].markets)) return g;
    const markets = {};
    for (const key of ["h2h", "spreads", "totals"]) {
      const matched = books[0].markets.filter(m => m?.key === key);
      const quote = matched.length === 1 ? marketQuotes(matched[0], away, home, now) : null;
      if (quote) markets[key] = quote;
    }
    if (!Object.keys(markets).length) return g;
    return { ...g, nfl_pregame_benchmark: { book:"DraftKings", source:"The Odds API", markets } };
  });
}

export async function readNflMarketSnapshot(storage, apiKey, {now = Date.now(), fetcher = fetch} = {}) {
  if (typeof apiKey !== "string" || !apiKey.trim()) return {status:"unconfigured"};
  const day = new Date(now).toISOString().slice(0, 10);
  const previous = await storage.get(objectKey) || {};
  if (previous.day === day && (now < previous.next || previous.count >= DAY_LIMIT)) {
    return {status:previous.status, snapshot: previous.snapshot};
  }
  // Reserve before making the request. The caller coalesces concurrent refreshes.
  const record = {day, count:(previous.day === day ? previous.count : 0) + 1,
    next:now + CACHE, snapshot:previous.snapshot, status:"unavailable"};
  await storage.put(objectKey, record);
  try {
    const url = new URL(ODDS_URL);
    url.search = new URLSearchParams({apiKey, bookmakers:"draftkings", markets:"h2h,spreads,totals", oddsFormat:"american"});
    const res = await fetcher(url.toString(), {signal:AbortSignal.timeout(3500)});
    const remaining = res.headers.get("x-requests-remaining");
    if (res.status === 429 || (remaining !== null && Number(remaining) <= RESERVE)) record.count = DAY_LIMIT;
    if (res.ok) {
      const events = await res.json();
      if (Array.isArray(events) && events.length <= 100) {
        record.snapshot = {fetchedAt:now, events};
        record.status = "checked";
      }
    }
  } catch {
    // Do not expose or log request URLs (they contain the API key).
  }
  await storage.put(objectKey, record);
  return {status:record.status, snapshot:record.snapshot};
}


// ESPN's pregame fields give a display benchmark; no bookmaker time is supplied.
const ESPN_NFL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard";
const chicagoDay = new Intl.DateTimeFormat("en-CA", {timeZone:"America/Chicago", year:"numeric", month:"2-digit", day:"2-digit"});
const rows = v => Array.isArray(v) ? v : [];
const scalar = (value, prefix = "") => {
  const clean = typeof value === "string" ? value.trim().replace("−","-").replace(prefix,"") : value;
  return typeof clean === "number" || (typeof clean === "string" && /^[+-]?\d+(?:\.\d+)?$/.test(clean)) ? Number(clean) : NaN;
};
export function nflBenchmarkDays(games, now = Date.now()) {
  return [...new Set(games.filter(g => pre(g, now) && kickoff(g.game_date_utc) <= now + 36 * 60 * MIN)
    .map(g => chicagoDay.format(new Date(g.game_date_utc)).replaceAll("-", "")))].slice(0, 2);
}
export async function readEspnNflMarkets(storage, day, {now = Date.now(), fetcher = fetch} = {}) {
  if (!/^\d{8}$/.test(day)) return null;
  const key = "nfl-espn-market-current-v1";
  const record = await storage.get(key) || {};
  const previous = record[day];
  if (previous?.checkedAt <= now && now - previous.checkedAt < 5 * MIN) return previous.snapshot;
  let snapshot = previous?.snapshot || null;
  try {
    const response = await fetcher(ESPN_NFL + "?dates=" + day, {signal:AbortSignal.timeout(3500)});
    if (response.ok) {
      const payload = await response.json();
      if (Array.isArray(payload?.events) && payload.events.length <= 50) snapshot = {fetchedAt:now, events:payload.events};
    }
  } catch { /* ESPN is optional; never block forecasts. */ }
  const next = Object.fromEntries(Object.entries(record).filter(([, row]) => fresh(row?.checkedAt, now)));
  next[day] = {checkedAt:now, snapshot};
  await storage.put(key, next);
  return snapshot;
}
function espnQuotes(odd) {
  const quotes = {};
  for (const [key,parent,sides,prefixes] of [
    ["h2h","moneyline",["away","home"],["",""]],
    ["spreads","pointSpread",["away","home"],["",""]],
    ["totals","total",["over","under"],[/^o\s*/i,/^u\s*/i]],
  ]) {
    const [a,b] = sides.map(side => odd?.[parent]?.[side]?.close);
    const [ap,bp] = [scalar(a?.odds),scalar(b?.odds)];
    if (!price(ap) || !price(bp)) continue;
    if (key === "h2h") quotes[key] = {away_price:ap,home_price:bp};
    else {
      const [al,bl] = [scalar(a?.line,prefixes[0]),scalar(b?.line,prefixes[1])];
      if (!half(al) || !half(bl)) continue;
      if (key === "spreads" && al === -bl && Math.abs(al) <= 75) quotes[key] = {away_price:ap,home_price:bp,away_point:al,home_point:bl};
      if (key === "totals" && al === bl && al > 0 && al <= 200) quotes[key] = {over_price:ap,under_price:bp,point:al};
    }
  }
  return quotes;
}
export function overlayNflEspnMarkets(games, snapshots, now = Date.now()) {
  return games.map(g => {
    if (!pre(g, now) || g.nfl_pregame_benchmark) return g;
    const tip = kickoff(g.game_date_utc), day = chicagoDay.format(new Date(tip)).replaceAll("-", "");
    const snapshot = snapshots?.[day];
    if (!fresh(snapshot?.fetchedAt, now)) return g;
    const matches = [];
    for (const event of rows(snapshot.events)) {
      const t = event?.status?.type;
      if (t?.state !== "pre" || t?.name !== "STATUS_SCHEDULED" || t?.completed !== false || !event?.id || kickoff(event.date) !== tip) continue;
      for (const c of rows(event.competitions)) {
        if (c?.date && kickoff(c.date) !== tip) continue;
        const [away, home] = ["away","home"].map(role => rows(c?.competitors).filter(x=>x?.homeAway === role));
        if (away.length === 1 && home.length === 1 && name(away[0].team?.displayName) === name(g.away_team)
          && name(home[0].team?.displayName) === name(g.home_team) && name(g.away_team) && name(g.home_team) && name(g.home_team) !== name(g.away_team)) matches.push(c);
      }
    }
    if (matches.length !== 1) return g;
    const odds = rows(matches[0].odds).filter(o=>String(o?.provider?.id) === "100" && [o.provider.name,o.provider.displayName].some(x=>name(x)==="draftkings"));
    if (odds.length !== 1) return g;
    const markets = espnQuotes(odds[0]);
    if (!Object.keys(markets).length) return g;
    return {...g,nfl_pregame_benchmark:{book:"DraftKings",source:"ESPN scoreboard",timestamp_kind:"feed_retrieval",
      retrieved_at_utc:new Date(snapshot.fetchedAt).toISOString(),book_quote_time_verified:false,markets}};
  });
}
