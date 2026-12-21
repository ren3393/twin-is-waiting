import type { Animal } from './matcher.ts'

/** Demo prices in Malaysian ringgit. Shelters set their own in a real installation. */
export const FOOD_PER_DAY = { dog: 6, cat: 4 }
export const VACCINE = 80
export const STERILIZATION = 200
export const MAX_GIFT = 500
export const MAX_GIFTS_PER_HOUR = 5

export interface Gift { animal: number; amount: number; tip: number; at: number }
export interface Option { id: string; label: string; amount: number }

/** Money still to be raised for care: food for the expected wait plus missing treatments. */
export function goal(animal: Animal): number {
  const days = Math.round(30 + 120 * animal.longWait)
  return days * FOOD_PER_DAY[animal.species] + (animal.vaccinated ? 0 : VACCINE) + (animal.sterilized ? 0 : STERILIZATION)
}

export function raised(animal: Animal, gifts: Gift[]): number {
  return gifts.reduce((sum, gift) => sum + (gift.animal === animal.id ? gift.amount : 0), 0)
}

/** Between 0 and 1: likely to wait long, and far from its goal. */
export function need(animal: Animal, gifts: Gift[]): number {
  return animal.longWait * Math.max(0, 1 - raised(animal, gifts) / goal(animal))
}

export function options(animal: Animal): Option[] {
  const food = FOOD_PER_DAY[animal.species]
  const list = [{ id: 'day', label: 'One day of food', amount: food }, { id: 'week', label: 'One week of food', amount: food * 7 }]
  if (!animal.vaccinated) list.push({ id: 'vaccine', label: 'Vaccination', amount: VACCINE })
  else if (!animal.sterilized) list.push({ id: 'sterilization', label: 'Part of the sterilization', amount: 50 })
  return list
}

/** Returns why a gift is refused, or null. The server of a real installation repeats these checks. */
export function refusal(gift: Gift, gifts: Gift[]): string | null {
  if (!Number.isInteger(gift.amount) || gift.amount < 1 || gift.amount > MAX_GIFT) return `Choose a whole amount between RM 1 and RM ${MAX_GIFT}.`
  if (!Number.isInteger(gift.tip) || gift.tip < 0 || gift.tip > gift.amount) return 'The platform tip cannot be larger than the gift.'
  if (gifts.filter((other) => gift.at - other.at < 3_600_000).length >= MAX_GIFTS_PER_HOUR) return 'That is a lot of gifts in one hour. Please try again later.'
  return null
}
