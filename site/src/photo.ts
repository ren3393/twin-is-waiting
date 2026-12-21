export const SIZE = 224
const MEAN = [0.485, 0.456, 0.406], DEVIATION = [0.229, 0.224, 0.225]
const MAX_FILE = 25 * 1024 * 1024

export async function openPhoto(file: Blob): Promise<ImageBitmap> {
  if (file.size > MAX_FILE) throw new Error('This photo is larger than 25 MB. Please choose a smaller one.')
  try {
    return await createImageBitmap(file, { imageOrientation: 'from-image' })
  } catch {
    throw new Error('This file could not be opened as a photo. JPG, PNG and WebP work.')
  }
}

/** Whole photo on a neutral square, like prepare() in the Python code. */
export function toTensor(photo: ImageBitmap): Float32Array {
  const canvas = new OffscreenCanvas(SIZE, SIZE), context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('This browser cannot read photos.')
  context.fillStyle = 'rgb(124,116,104)'
  context.fillRect(0, 0, SIZE, SIZE)
  context.imageSmoothingQuality = 'high'
  const scale = SIZE / Math.max(photo.width, photo.height)
  const width = Math.max(1, Math.round(photo.width * scale)), height = Math.max(1, Math.round(photo.height * scale))
  context.drawImage(photo, Math.floor((SIZE - width) / 2), Math.floor((SIZE - height) / 2), width, height)
  const pixels = context.getImageData(0, 0, SIZE, SIZE).data, area = SIZE * SIZE, tensor = new Float32Array(3 * area)
  for (let at = 0; at < area; at++) for (let channel = 0; channel < 3; channel++) tensor[channel * area + at] = (pixels[at * 4 + channel]! / 255 - MEAN[channel]!) / DEVIATION[channel]!
  return tensor
}
