import { drawCard } from './card.ts'
import { FOOD_PER_DAY, goal, need, options, raised, refusal } from './funding.ts'
import type { Gift } from './funding.ts'
import { chooseTwin, closest, project, readIndex } from './matcher.ts'
import type { Animal, Index, Match } from './matcher.ts'
import { openPhoto, toTensor } from './photo.ts'
import { embed } from './vision.ts'

const STORE = 'twin-gifts'
const LOOKALIKES = 12
// Measured by twins.reject: refuses 88% of photos of objects and 3% of photos of pets.
const NO_ANIMAL = 0.2

function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id)
  if (!found) throw new Error(`missing element ${id}`)
  return found as T
}

let index: Index | undefined
let mine: ImageBitmap | undefined
let matches: Match[] = []
let current: Match | undefined
let shown = new Set<number>()
let run = 0
let gifts = readGifts()

function readGifts(): Gift[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORE) ?? '[]')
    return Array.isArray(saved) ? saved.filter((gift): gift is Gift => ['animal', 'amount', 'tip', 'at'].every((key) => Number.isFinite((gift as Record<string, unknown> | null)?.[key]))) : []
  } catch {
    return []
  }
}

function keepGifts(): void {
  try { localStorage.setItem(STORE, JSON.stringify(gifts)) } catch { /* Private windows may refuse storage; the page still works. */ }
}

function say(message: string): void { element('status').textContent = message }

function fail(error: unknown): void {
  const box = element('error')
  box.textContent = error instanceof Error ? error.message : 'Something went wrong. Please try another photo.'
  box.hidden = false
  say('The twin appears here.')
  element('progress').hidden = true
}

function age(months: number): string {
  if (months < 12) return `${Math.max(months, 1)} month${months > 1 ? 's' : ''} old`
  const years = Math.floor(months / 12)
  return `${years} year${years > 1 ? 's' : ''} old`
}

function colours(animal: Animal): string { return new Intl.ListFormat('en').format(animal.colours).toLowerCase() }

function picture(animal: Animal): string { return `animals/${animal.id}.webp` }

async function catalogue(): Promise<Index> {
  if (index) return index
  const [catalog, vectors] = await Promise.all([fetch('catalog.json'), fetch('vectors.bin')])
  if (!catalog.ok || !vectors.ok) throw new Error('The list of animals could not be loaded. Please reload the page.')
  return (index = readIndex(await catalog.json(), await vectors.arrayBuffer()))
}

function updateMeter(animal: Animal): void {
  const total = goal(animal), sum = Math.min(raised(animal, gifts), total)
  element('meter-fill').style.width = `${(sum / total) * 100}%`
  element('meter-text').textContent = `RM ${sum} of RM ${total} for food and treatments in this demo`
}

async function showTwin(match: Match): Promise<void> {
  const animal = match.animal, photo = element<HTMLImageElement>('twin-photo')
  current = match
  shown.add(animal.id)
  photo.src = picture(animal)
  photo.alt = `${animal.name}, a ${colours(animal)} ${animal.species}`
  await photo.decode()
  if (current !== match) return
  photo.hidden = false
  element('twin-empty').hidden = true
  element('link').classList.add('on')
  element('twin-caption').textContent = animal.name
  element('twin-title').textContent = `Meet ${animal.name}`
  element('twin-facts').textContent = `${animal.breed}, ${age(animal.ageMonths)}, ${colours(animal)}.`
  element('twin-wait').textContent = `Out of 100 animals with a listing like this, about ${Math.round(animal.longWait * 100)} were still waiting after 100 days.`
  element('gift-name').textContent = animal.name
  element('thanks').hidden = true
  const list = element('options')
  list.replaceChildren(...options(animal).map((option, at) => {
    const label = document.createElement('label'), input = document.createElement('input'), text = document.createElement('span'), price = document.createElement('b')
    label.className = 'option'
    Object.assign(input, { type: 'radio', name: 'gift', value: String(option.amount), checked: at === 0 })
    text.textContent = option.label
    price.textContent = `RM ${option.amount}`
    label.append(input, text, price)
    return label
  }))
  updateMeter(animal)
  updatePay()
  element('next').hidden = matches.every((other) => shown.has(other.animal.id))
  element('result').hidden = false
  if (mine) drawCard(element<HTMLCanvasElement>('card'), mine, await createImageBitmap(photo), animal.name, `${animal.name} looks just like my pet.`)
  element('share').hidden = false
}

function selected(): { amount: number; tip: number } {
  const amount = Number(element('options').querySelector<HTMLInputElement>('input:checked')?.value)
  return { amount, tip: element<HTMLInputElement>('tip').checked ? Math.max(1, Math.round(amount * 0.1)) : 0 }
}

function updatePay(): void {
  const { amount } = selected()
  element('tip-text').textContent = `Add RM ${Math.max(1, Math.round(amount * 0.1))} to keep PetFinder.my running`
  element('pay').textContent = `Give RM ${amount + selected().tip}`
}

async function start(file: Blob): Promise<void> {
  const turn = ++run
  element('error').hidden = true
  try {
    const photo = await openPhoto(file)
    if (turn !== run) return
    mine = photo
    const preview = element<HTMLImageElement>('mine-photo')
    URL.revokeObjectURL(preview.src)
    preview.src = URL.createObjectURL(file)
    preview.hidden = false
    element('drop').hidden = true
    element('mine-caption').textContent = 'Your pet. Tap to change the photo'
    for (const id of ['twin-photo', 'result', 'share']) element(id).hidden = true
    element('link').classList.remove('on')
    element('twin-empty').hidden = false
    element('twin-caption').textContent = 'The twin'
    say('Loading the look-alike model, once only')
    const bar = element<HTMLProgressElement>('progress')
    bar.hidden = false
    const [list, embedding] = await Promise.all([catalogue(), embed(toTensor(photo), (share) => { bar.value = share; if (share >= 1) say('Comparing faces and coats') })])
    if (turn !== run) return
    bar.hidden = true
    matches = closest(project(embedding, list), list, LOOKALIKES)
    if (!matches[0] || matches[0].similarity < NO_ANIMAL) throw new Error('We could not see a cat or dog clearly. Try a photo where your pet fills the picture.')
    shown = new Set()
    await showTwin(chooseTwin(matches, (animal) => need(animal, gifts)))
  } catch (error) {
    if (turn === run) fail(error)
  }
}

element<HTMLInputElement>('file').addEventListener('change', (event) => {
  const input = event.target as HTMLInputElement, file = input.files?.[0]
  if (file) void start(file)
  input.value = ''
})
for (const [type, on] of [['dragover', true], ['dragleave', false], ['drop', false]] as const) {
  element('mine').addEventListener(type, (event) => {
    event.preventDefault()
    element('drop').classList.toggle('over', on)
    const file = type === 'drop' ? event.dataTransfer?.files[0] : undefined
    if (file) void start(file)
  })
}
element('next').addEventListener('click', () => {
  const next = matches.find((match) => !shown.has(match.animal.id))
  if (next) showTwin(next).catch(fail)
})
element('options').addEventListener('change', updatePay)
element('tip').addEventListener('change', updatePay)
element('gift').addEventListener('submit', (event) => {
  event.preventDefault()
  if (!current) return
  const animal = current.animal, gift: Gift = { animal: animal.id, ...selected(), at: Date.now() }, problem = refusal(gift, gifts), thanks = element('thanks')
  if (!problem) {
    gifts = [...gifts, gift]
    keepGifts()
    updateMeter(animal)
  }
  const days = Math.floor(gift.amount / FOOD_PER_DAY[animal.species])
  thanks.textContent = problem ?? `Thank you. That equals ${days} day${days === 1 ? '' : 's'} of food for ${animal.name}. (Simulated)`
  thanks.hidden = false
})
element('save').addEventListener('click', () => {
  element<HTMLCanvasElement>('card').toBlob((blob) => {
    if (!blob) return
    const link = document.createElement('a')
    link.href = URL.createObjectURL(blob)
    link.download = 'twin-is-waiting.png'
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 10_000)
  }, 'image/png')
})
for (const name of ['sample-1', 'sample-2', 'sample-3']) {
  const button = document.createElement('button'), image = document.createElement('img')
  button.type = 'button'
  image.src = `samples/${name}.webp`
  image.alt = 'Use this sample photo'
  button.append(image)
  button.addEventListener('click', () => { fetch(image.src).then((response) => response.blob()).then(start).catch(fail) })
  element('samples').append(button)
}
