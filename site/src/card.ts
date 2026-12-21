function cover(context: CanvasRenderingContext2D, picture: ImageBitmap, x: number, y: number, size: number): void {
  const side = Math.min(picture.width, picture.height)
  context.save()
  context.beginPath()
  context.roundRect(x, y, size, size, 36)
  context.clip()
  context.drawImage(picture, (picture.width - side) / 2, (picture.height - side) / 2, side, side, x, y, size, size)
  context.restore()
}

export function drawCard(canvas: HTMLCanvasElement, mine: ImageBitmap, twin: ImageBitmap, name: string, line: string): void {
  const context = canvas.getContext('2d')
  if (!context) return
  context.fillStyle = '#eef2fb'
  context.fillRect(0, 0, 1200, 630)
  context.fillStyle = '#ffc83d'
  context.fillRect(420, 250, 360, 20)
  cover(context, mine, 60, 60, 400)
  cover(context, twin, 740, 60, 400)
  context.fillStyle = '#1b2440'
  context.textAlign = 'center'
  context.font = '700 30px system-ui, sans-serif'
  context.fillText('My pet', 260, 500)
  context.fillText(name, 940, 500)
  context.font = '800 38px system-ui, sans-serif'
  context.fillText(line, 600, 575, 1100)
}
