// Records the demo video of the built site: real clicks at real speed, captions below the page.
// Usage: node scripts/record.mjs <output folder> <photo without an animal> <notebook figure>
import { execFileSync } from 'node:child_process'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import puppeteer from 'puppeteer-core'
import { serve } from './serve.mjs'

const [out, object, figure] = process.argv.slice(2)
const WIDTH = 1280, HEIGHT = 720, CAPTION = 84
const { server, address } = await serve()
const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? '/usr/bin/google-chrome-stable', headless: true, defaultViewport: { width: WIDTH, height: HEIGHT - CAPTION } })
const sleep = (seconds) => new Promise((done) => setTimeout(done, seconds * 1000))
const captions = []

const slide = (body) => `<!doctype html><style>body{margin:0;height:100vh;display:grid;place-content:center;gap:22px;background:#eef2fb;color:#1b2440;font:26px system-ui,sans-serif}h1{margin:0;font-size:44px}td,th{padding:9px 26px 9px 0;text-align:left}img{width:1120px}small{font-size:19px;color:#5a6484}</style>${body}`
try {
  const page = await browser.newPage()
  await page.goto(address)
  // A visible pointer, because the headless browser draws none.
  await page.evaluate(() => {
    const dot = document.createElement('div')
    dot.style.cssText = 'position:fixed;z-index:9;width:26px;height:26px;margin:-13px;border-radius:50%;background:#ffc83dcc;border:3px solid #1b2440;pointer-events:none;left:50%;top:60%'
    document.body.append(dot)
    addEventListener('mousemove', (event) => { dot.style.left = `${event.clientX}px`; dot.style.top = `${event.clientY}px` })
    document.documentElement.style.scrollBehavior = 'smooth'
  })
  const recorder = await page.screencast({ path: join(out, 'raw.webm') })
  const start = Date.now()
  const say = (text) => captions.push({ at: (Date.now() - start) / 1000, text })
  const click = async (selector) => {
    await page.$eval(selector, (node) => node.scrollIntoView({ block: 'center' }))
    await sleep(1)
    const box = await (await page.$(selector)).boundingBox()
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2, { steps: 25 })
    await sleep(0.4)
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2)
  }
  const top = () => page.evaluate(() => document.querySelector('.pair').scrollIntoView({ block: 'start' }))
  const twin = async () => { await sleep(0.3); await page.waitForSelector('#result:not([hidden])', { timeout: 60_000 }) }

  say('Your pet has a twin without a home.')
  await sleep(6)
  say('Pick a photo of your pet. The model runs in the browser, so the photo never leaves the device.')
  await click('#samples button:nth-of-type(1)')
  await top(); await twin(); await sleep(7)
  say('It works for cats and dogs, in about a second on this computer once the model is loaded.')
  await click('#samples button:nth-of-type(2)')
  await top(); await twin(); await sleep(6)
  say('Not convinced? Ask for another look-alike. Nearly equal matches are ordered by need.')
  await click('#next')
  await sleep(1); await top(); await sleep(6)
  say('Give a day of food, a week, or part of a treatment. Payments are simulated in this demo.')
  await click('.option:nth-of-type(2)')
  await sleep(2)
  await click('#pay')
  await sleep(5)
  say('Save a card with both animals and send it to friends.')
  await page.$eval('#share', (node) => node.scrollIntoView({ block: 'center' }))
  await sleep(6)
  say('Photos without a cat or dog are refused instead of getting a random match.')
  await top()
  await (await page.$('#file')).uploadFile(object)
  await page.waitForSelector('#error:not([hidden])', { timeout: 60_000 })
  await page.$eval('#error', (node) => node.scrollIntoView({ block: 'center' }))
  await sleep(6)
  // The site's own content policy would block the styles of the slides.
  await page.goto('about:blank')
  const show = async (body, seconds) => { await page.setContent(slide(body)); await sleep(seconds) }
  say('Can it really recognize an animal? We tested it on other photos of 1,093 unseen animals.')
  await show('<h1>Right animal found first</h1><table><tr><td>Chance<td>0.1%<tr><td>Colour histogram<td>21%<tr><td>DINOv2-small<td>55%<tr><th>With our projection<th>61%</table><small>Split by rescuer. Among animals of one rescuer: 87%, chance 9%.</small>', 10)
  say('Pets and their twins: the first seven test animals, not hand-picked.')
  await show(`<img src="data:image/png;base64,${(await readFile(figure)).toString('base64')}">`, 9)
  say('Among nearly equal look-alikes, we show the animal that will probably wait longest.')
  await show('<h1>Animals shown that really waited over 100 days</h1><table><tr><td>Always the closest animal<td>23%<tr><th>Closest, then need<th>34%</table><small>Expected waits come from a model that never saw the animal\'s rescuer.</small>', 9)
  say('No server is needed, so hosting and inference cost nothing per visitor.')
  await show('<h1>Twin Is Waiting</h1><p>Static site. Vision model in the browser. Simulated payments.</p><small>Photos and facts: PetFinder.my Adoption Prediction dataset (Kaggle), historical demo data.</small>', 9)
  const length = (Date.now() - start) / 1000
  // The recorder writes a picture when the next one arrives, so the last slide needs a successor.
  await page.evaluate(() => { document.body.style.opacity = '0.99' })
  await sleep(1)
  await recorder.stop()

  const stamp = (seconds) => new Date(seconds * 1000).toISOString().slice(11, 23).replace('.', ',')
  const lines = captions.map(({ at, text }, i) => `${i + 1}\n${stamp(at)} --> ${stamp(captions[i + 1]?.at ?? length)}\n${text}\n`)
  await writeFile(join(out, 'captions.srt'), lines.join('\n'))
  const style = 'FontName=Noto Sans,FontSize=14,PrimaryColour=&H00FFFFFF,Outline=0,Shadow=0,MarginV=8'
  execFileSync('ffmpeg', ['-y', '-v', 'error', '-i', 'raw.webm', '-vf', `pad=${WIDTH}:${HEIGHT}:0:0:color=0x1b2440,subtitles=captions.srt:force_style='${style}'`, '-r', '30', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', 'demo.mp4'], { cwd: out, stdio: 'inherit' })
  console.log(`${length.toFixed(0)} s, ${captions.length} captions`)
} finally {
  await browser.close()
  server.close()
}
