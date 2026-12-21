export interface Animal {
  id: number; name: string; species: 'dog' | 'cat'; ageMonths: number; sex: string; breed: string
  colours: string[]; vaccinated: boolean; sterilized: boolean; longWait: number
}

export interface Index { size: number; mean: Float32Array; matrix: Float32Array; vectors: Float32Array; animals: Animal[] }

export interface Match { animal: Animal; similarity: number }

export function readIndex(catalog: { size: number; input: number; animals: Animal[] }, buffer: ArrayBuffer): Index {
  const { size, input, animals } = catalog
  const numbers = new Float32Array(buffer)
  if (numbers.length !== input + input * size + animals.length * size) throw new Error('The catalogue files do not belong together.')
  return { size, animals, mean: numbers.subarray(0, input), matrix: numbers.subarray(input, input + input * size), vectors: numbers.subarray(input + input * size) }
}

function normalized(values: Float32Array): Float32Array {
  const length = Math.max(Math.hypot(...values), 1e-9)
  return values.map((value) => value / length)
}

/** The same steps as Projection.apply in the Python notebook. */
export function project(embedding: Float32Array, index: Index): Float32Array {
  const input = normalized(embedding), output = new Float32Array(index.size)
  for (let row = 0; row < input.length; row++) {
    const value = input[row]! - index.mean[row]!
    for (let column = 0; column < index.size; column++) output[column]! += value * index.matrix[row * index.size + column]!
  }
  return normalized(output)
}

/** Class token next to the mean of the patch tokens. */
export function pool(tokens: Float32Array, width: number): Float32Array {
  const result = new Float32Array(width * 2), patches = tokens.length / width - 1
  for (let at = 0; at < tokens.length; at++) {
    if (at < width) result[at] = tokens[at]!
    else result[width + (at % width)]! += tokens[at]! / patches
  }
  return result
}

export function closest(vector: Float32Array, index: Index, count: number): Match[] {
  return index.animals.map((animal, row) => {
    let similarity = 0
    for (let column = 0; column < index.size; column++) similarity += vector[column]! * index.vectors[row * index.size + column]!
    return { animal, similarity }
  }).sort((a, b) => b.similarity - a.similarity).slice(0, count)
}

/** Among almost equally good look-alikes, the one with the greatest unmet need is shown first. */
export function chooseTwin(matches: Match[], need: (animal: Animal) => number, tolerance = 0.05): Match {
  const best = matches[0]
  if (!best) throw new Error('The catalogue is empty.')
  return matches.filter((match) => match.similarity >= best.similarity - tolerance)
    .reduce((chosen, match) => (need(match.animal) > need(chosen.animal) ? match : chosen))
}
