import assert from 'node:assert/strict'
import test from 'node:test'
import { goal, MAX_GIFTS_PER_HOUR, need, options, raised, refusal } from '../src/funding.ts'
import { chooseTwin, closest, pool, project, readIndex } from '../src/matcher.ts'
import type { Animal } from '../src/matcher.ts'

const animal = (id: number, longWait = 0.5): Animal => ({ id, name: 'A', species: 'cat', ageMonths: 3, sex: 'male', breed: 'x', colours: [], vaccinated: true, sterilized: true, longWait })
const index = readIndex({ size: 2, input: 2, animals: [animal(0, 0.1), animal(1, 0.9), animal(2, 0.9)] }, new Float32Array([0, 0, 1, 0, 0, 1, 1, 0, 0.999, 0.0447, 0, 1]).buffer)

test('the nearest animals come first', () => {
  assert.deepEqual(closest(project(new Float32Array([5, 0]), index), index, 3).map((match) => match.animal.id), [0, 1, 2])
})

test('need decides only between almost equal look-alikes', () => {
  const matches = closest(project(new Float32Array([5, 0]), index), index, 3)
  assert.equal(chooseTwin(matches, (a) => need(a, [])).animal.id, 1)
  const funded = [{ animal: 1, amount: goal(animal(1, 0.9)), tip: 0, at: 0 }]
  assert.equal(chooseTwin(matches, (a) => need(a, funded)).animal.id, 0)
})

test('files from different builds are refused', () => {
  assert.throws(() => readIndex({ size: 2, input: 2, animals: [animal(0)] }, new Float32Array(3).buffer))
})

test('tokens are pooled into class token and patch mean', () => {
  assert.deepEqual([...pool(new Float32Array([1, 2, 3, 4, 5, 6]), 2)], [1, 2, 4, 5])
})

test('gifts are limited and counted per animal', () => {
  const gift = { animal: 1, amount: 10, tip: 0, at: 1000 }
  assert.equal(refusal(gift, []), null)
  for (const amount of [0, -5, 1.5, 501, NaN]) assert.ok(refusal({ ...gift, amount }, []))
  assert.ok(refusal({ ...gift, tip: 11 }, []))
  assert.ok(refusal(gift, Array(MAX_GIFTS_PER_HOUR).fill(gift)))
  assert.equal(refusal({ ...gift, at: 4_000_000 }, Array(MAX_GIFTS_PER_HOUR).fill(gift)), null)
  assert.equal(raised(animal(1), [gift, { ...gift, animal: 2 }]), 10)
})

test('an animal that waits longer needs more, and missing treatments are offered', () => {
  assert.ok(goal(animal(0, 0.9)) > goal(animal(0, 0.1)))
  assert.ok(options({ ...animal(0), vaccinated: false }).some((option) => option.id === 'vaccine'))
})
