// Contract verification against a live kiri-server.
//
// The core assertion replicates yominoki's computeBodyOffsets exactly:
//   const slice = reading.text.slice(s.begin + t.begin, s.begin + t.end)
//   if (slice !== t.surface) -> warn and DROP the token
// If that check fails here, yominoki would silently shed tokens.

const BASE = "http://127.0.0.1:8081"

interface Morpheme {
  surface: string
  reading_kata: string | null
  dictionary_form: string | null
  pos: string
  pos_full: string
  begin: number
  end: number
}
interface Sentence { text: string; begin: number; end: number; tokens: Morpheme[] }
interface TokenizeResponse { sentences: Sentence[] }

let failures = 0
const fail = (m: string) => { console.log(`  FAIL ${m}`); failures++ }
const pass = (m: string) => console.log(`  ok   ${m}`)

/** The invariant the consumer enforces, in UTF-16 space. */
function checkOffsets(label: string, text: string, res: TokenizeResponse) {
  let tokens = 0
  for (const s of res.sentences) {
    if (text.slice(s.begin, s.end) !== s.text) {
      fail(`${label}: sentence slice(${s.begin},${s.end}) !== sentence.text`)
      return
    }
    for (const t of s.tokens) {
      const slice = text.slice(s.begin + t.begin, s.begin + t.end)
      if (slice !== t.surface) {
        fail(`${label}: slice(${s.begin + t.begin},${s.begin + t.end}) === ${JSON.stringify(slice)} !== surface ${JSON.stringify(t.surface)}`)
        return
      }
      tokens++
    }
  }
  pass(`${label}: ${res.sentences.length} sentence(s), ${tokens} token(s) all offset-valid`)
}

async function tokenize(text: string): Promise<TokenizeResponse> {
  const r = await fetch(`${BASE}/tokenize`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  })
  if (!r.ok) throw new Error(`tokenize ${r.status}`)
  return r.json() as Promise<TokenizeResponse>
}

console.log("POST /tokenize — offset invariant")
const cases: [string, string][] = [
  ["plain", "これはペンです。日本語を勉強しています。"],
  ["multi-sentence", "おはよう。元気ですか？はい！\n次の行です。"],
  ["non-BMP kanji", "𠮷野家で牛丼を食べた。"],
  ["emoji (surrogate pair)", "今日は晴れ☀️🍣寿司を食べた。"],
  ["latin mixed", "PDFをdownloadしてEmailで送る。"],
  ["numbers", "二百五十円を払った。2026年8月3日。"],
  ["unterminated tail", "終わりの文はここ"],
]
for (const [label, text] of cases) {
  try { checkOffsets(label, text, await tokenize(text)) }
  catch (e) { fail(`${label}: ${(e as Error).message}`) }
}

console.log("\nfield contract")
{
  const res = await tokenize("日本語を勉強しています。")
  const t = res.sentences[0]!.tokens[0]!
  const keys = Object.keys(t).sort().join(",")
  const want = ["surface","reading_kata","dictionary_form","pos","pos_full","begin","end"].sort().join(",")
  keys === want ? pass(`morpheme keys exactly: ${want}`) : fail(`keys ${keys} !== ${want}`)
  typeof t.pos === "string" && t.pos.length > 0 ? pass(`pos populated (${t.pos})`) : fail("pos empty")
  t.pos_full.split(",").length === 6 ? pass(`pos_full has 6 fields (${t.pos_full})`) : fail(`pos_full: ${t.pos_full}`)
}

console.log("\nPOST /tokenize/batch")
{
  const texts = ["これはペンです。", "日本語。", "𠮷野家。"]
  const r = await fetch(`${BASE}/tokenize/batch`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ texts }),
  })
  const data = (await r.json()) as { results: TokenizeResponse[] }
  data.results.length === texts.length
    ? pass(`returned ${data.results.length} results for ${texts.length} texts`)
    : fail(`got ${data.results.length} results`)
  texts.forEach((t, i) => checkOffsets(`batch[${i}]`, t, data.results[i]!))
}

console.log("\nWS /tokenize/stream — ordering under load")
await new Promise<void>((resolve) => {
  const ws = new WebSocket(`ws://127.0.0.1:8081/tokenize/stream`)
  // Distinct per-index text so a reordered reply is detectable.
  const batches: string[][] = []
  for (let b = 0; b < 5; b++) {
    batches.push(Array.from({ length: 40 }, (_, i) => `${b}${i}番目の文です。`))
  }
  const expected = batches.flat()
  const received: string[] = []

  ws.addEventListener("open", () => { for (const b of batches) ws.send(JSON.stringify({ texts: b })) })
  ws.addEventListener("message", (ev) => {
    const data = JSON.parse(ev.data as string) as { results: TokenizeResponse[] }
    for (const r of data.results) received.push(r.sentences.map((s) => s.text).join(""))
    if (received.length >= expected.length) {
      received.length === expected.length
        ? pass(`received ${received.length} results for ${expected.length} sent`)
        : fail(`count ${received.length} !== ${expected.length}`)
      const ordered = expected.every((t, i) => received[i] === t)
      ordered ? pass("results returned in send order across 5 batches")
              : fail(`ORDER VIOLATION — first mismatch at ${expected.findIndex((t, i) => received[i] !== t)}`)
      ws.close(); resolve()
    }
  })
  ws.addEventListener("error", () => { fail("ws error"); resolve() })
  setTimeout(() => { fail("ws timeout"); try { ws.close() } catch {} ; resolve() }, 30000)
})

console.log(`\n${failures === 0 ? "ALL CHECKS PASSED" : `${failures} FAILURE(S)`}`)
process.exit(failures === 0 ? 0 : 1)
