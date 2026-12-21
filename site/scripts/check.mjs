// Runs the built site in Chrome: photo, twin, gift, bad file. Screenshots go to the folder given as argument.
import assert from 'node:assert/strict'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import puppeteer from 'puppeteer-core'
import { dist, serve } from './serve.mjs'

const shots = process.argv[2]
const { server, address } = await serve()
const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? '/usr/bin/google-chrome-stable', headless: true })
try {
  const page = await browser.newPage(), problems = []
  page.on('console', (message) => { if (message.type() === 'error') problems.push(message.text()) })
  page.on('pageerror', (error) => problems.push(String(error)))
  page.on('request', (request) => { if (!/^(blob:|data:)/.test(request.url()) && !request.url().startsWith(address)) problems.push(`outside request: ${request.url()}`) })
  await page.setViewport({ width: 1180, height: 900 })
  await page.goto(address)
  if (shots) await page.screenshot({ path: join(shots, 'start.png') })
  const text = (id) => page.$eval(`#${id}`, (node) => node.textContent)
  const twin = async () => { await page.waitForSelector('#result:not([hidden])', { timeout: 60_000 }); return text('twin-title') }
  for (const number of [1, 2, 3]) {
    const start = Date.now()
    await page.click(`#samples button:nth-of-type(${number})`)
    await page.waitForSelector('#result[hidden]', { timeout: 5000 }).catch(() => {})
    console.log(`sample ${number}: ${await twin()} in ${Date.now() - start} ms, ${await text('twin-facts')}`)
    if (shots) await page.screenshot({ path: join(shots, `twin-${number}.png`), fullPage: true })
  }
  // An animal's own photo must lead back to it, or the browser computes something else than the Python code.
  const { animals } = JSON.parse(await readFile(join(dist, 'catalog.json'), 'utf8'))
  for (const at of [3, 60, 130, 200]) {
    await (await page.$('#file')).uploadFile(join(dist, `animals/${at}.webp`))
    await page.waitForSelector('#result[hidden]', { timeout: 5000 }).catch(() => {})
    assert.equal(await twin(), `Meet ${animals[at].name}`)
  }
  const first = await text('twin-title')
  await page.click('#next')
  await page.waitForFunction((old) => document.querySelector('#twin-title').textContent !== old, {}, first)
  await page.click('#pay')
  assert.match(await text('thanks'), /^Thank you/)
  assert.doesNotMatch(await text('meter-text'), /^RM 0 /)
  for (let i = 0; i < 5; i++) await page.click('#pay')
  assert.match(await text('thanks'), /one hour/)
  await writeFile('/tmp/not-a-photo.jpg', 'plain text')
  await (await page.$('#file')).uploadFile('/tmp/not-a-photo.jpg')
  await page.waitForSelector('#error:not([hidden])')
  assert.match(await text('error'), /could not be opened/)
  const object = process.argv[3]
  if (object) {
    await (await page.$('#file')).uploadFile(object)
    await page.waitForFunction(() => /could not see a cat or dog/.test(document.querySelector('#error').textContent))
    assert.ok(await page.$('#result[hidden]'), 'a photo without an animal still shows a twin')
  }
  await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 2 })
  await page.evaluate(() => scrollTo(0, 0))
  if (shots) await page.screenshot({ path: join(shots, 'phone.png') })
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'the page scrolls sideways on a phone')
  assert.deepEqual(problems, [])
  console.log('browser check passed')
} finally {
  await browser.close()
  server.close()
}
