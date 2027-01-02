import { useState, useRef, type PointerEvent } from 'react'


function Canvas() {
    const canvasRef = useRef<HTMLCanvasElement>(null)
    const smallRef = useRef<HTMLCanvasElement>(null)
    const [digit, setDigit] = useState<number | null>(null)
    const [guesses, setGuesses] = useState<{ digit: number; probability: number }[]>([])
    const lastPrediction = useRef(0)
    
    function clearButton() {
        const canvas = canvasRef.current
        if (!canvas) return

        const pen = canvas.getContext("2d")
        if (!pen) return
        
        pen.fillStyle = "black"
        pen.fillRect(0, 0, 280, 280)
        setDigit(null)
        setGuesses([])
    }
    function findBox() {
        const big = canvasRef.current
        if (!big) return
        const pen = big.getContext("2d")
        if (!pen) return

        const pixels = pen.getImageData(0, 0, 280, 280).data
        let left = 280
        let right = 0
        let top = 280
        let bottom = 0

        for (let y = 0; y < 280; y++) {
            for (let x = 0; x < 280; x++) {
                const red = pixels[4 * (y * 280 + x)]
                if (red > 0) {
                    left = Math.min(left, x)
                    right = Math.max(right, x)
                    top = Math.min(top, y)
                    bottom = Math.max(bottom, y)
                }
            }
        }
        if (right < left) return
        return { left, right, top, bottom }
    }

    function shrink(){
        const big = canvasRef.current
        const small = smallRef.current
        if (!big || !small) return

        const smallCanvas = smallRef.current
        if (!smallCanvas) return

        const pen = smallCanvas.getContext("2d")
        if (!pen) return

        pen.imageSmoothingQuality = "high"
        pen.fillStyle = "black"
        pen.fillRect(0, 0, 28, 28)
        const box = findBox()
        if (!box) return

        const width = box.right - box.left + 1
        const height = box.bottom - box.top + 1
        const scale = 20 / Math.max(width, height)
        const newWidth = width * scale
        const newHeight = height * scale

        pen.drawImage(
            big,
            box.left, box.top, width, height,
            (28 - newWidth) / 2, (28 - newHeight) / 2, newWidth, newHeight
        )

        const pixels = pen.getImageData(0, 0, 28, 28).data
        const numbers: number[] = []
        for (let i = 0; i < 784; i++) {
            numbers.push(pixels[4 * i] / 255)
        }
        return numbers
    }
    async function predict() {
        const numbers = shrink()
        if (!numbers) return
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pixels: numbers }),
        })
        const result = await response.json()
        const probabilities: number[] = result.probabilities
        const pairs = probabilities.map((p,i) => ({digit:i, probability: p}))
        pairs.sort((a, b) => b.probability - a.probability)
        setGuesses(pairs)
        setDigit(result.digit)
    }
    function handleDown(event: PointerEvent<HTMLCanvasElement>) {
        const x = event.nativeEvent.offsetX
        const y = event.nativeEvent.offsetY

        const canvas = canvasRef.current
        if (!canvas) return

        const pen = canvas.getContext("2d")
        if (!pen) return

        pen.strokeStyle = "white"
        pen.lineWidth = 20
        pen.lineCap = "round"

        pen.beginPath()
        pen.moveTo(x + 0.01 ,y)
        pen.lineTo(x,y)
        pen.stroke()
    }   

    function handleMove(event: PointerEvent<HTMLCanvasElement>) {
        if (event.buttons !== 1) return
        const x = event.nativeEvent.offsetX
        const y = event.nativeEvent.offsetY
        
        const canvas = canvasRef.current
        if (!canvas) return

        const pen = canvas.getContext("2d")
        if (!pen) return

        pen.strokeStyle = "white"
        pen.lineWidth = 20
        pen.lineCap = "round"

        pen.lineTo(x,y)
        pen.stroke()
        pen.beginPath()
        pen.moveTo(x,y)
        const now = performance.now()

        if(now - lastPrediction.current >= 100){
            lastPrediction.current = now
            predict()
        }
        
    }

    return (
        <>
            <div className= "flex justify-center gap-8 p-8">
                <div>
                    <canvas className = "bg-black justify" width = "280" height = "280" ref={canvasRef} onPointerDown={handleDown} onPointerMove={handleMove} onPointerUp={predict}> Canvas test </canvas>
                    <canvas 
                        ref = {smallRef}
                        width = "28"
                        height = "28"
                        className = "bg-black w-[140px] h-[140px] [image-rendering:pixelated]"
                    /> 
                    <button onClick={clearButton}> Clear </button>
                </div>
                <div className = "w-64">
                    <p>Prediction: {digit}</p>
                    <ul>
                        {guesses.map((guess) => (
                            <li key={guess.digit}>
                                {guess.digit}: {(guess.probability * 100).toFixed(1)}%
                                <div className="h-4 bg-green-500" style={{width: `${guess.probability * 200}px` }}> </div>
                            </li>
                        ))}
                    </ul>
                </div>
            </div>
        </>
    )
}


export default Canvas