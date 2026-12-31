import { useRef, type PointerEvent } from 'react'


function Canvas() {
    const canvasRef = useRef<HTMLCanvasElement>(null)
    const smallRef = useRef<HTMLCanvasElement>(null)
    function clearButton() {
        const canvas = canvasRef.current
        if (!canvas) return

        const pen = canvas.getContext("2d")
        if (!pen) return
        
        pen.fillStyle = "black"
        pen.fillRect(0, 0, 280, 280)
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
        pen.drawImage(big, 0, 0, 28, 28)

        const pixels = pen.getImageData(0, 0, 28, 28).data
        const numbers: number[] = []
        for (let i = 0; i < 784; i++) {
            numbers.push(pixels[4 * i] / 255)
        }
        return numbers
    }
    async function predict() {
        const numbers = shrink()
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pixels: numbers }),
        })
        const result = await response.json()
        console.log(result)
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
    }

    return (
        <>
            <canvas className = "bg-black" width = "280" height = "280" ref={canvasRef} onPointerDown={handleDown} onPointerMove={handleMove}> Canvas test </canvas>
            <canvas 
                ref = {smallRef}
                width = "28"
                height = "28"
                className = "bg-black w-[140px] h-[140px] [image-rendering:pixelated]"
            /> 
            <button onClick={clearButton}> Clear </button>
            <button onClick={shrink}> Shrink </button>
            <button onClick={predict}> Predict </button>
        </>
    )
}


export default Canvas