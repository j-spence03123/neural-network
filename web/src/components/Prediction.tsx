import {useState} from 'react'

type PredictionsProps = {
    digit: number | null
    guesses: { digit: number; probability: number }[]
}

function Predictions({ digit, guesses }: PredictionsProps){
    return(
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
    )
}

export default Predictions