import { useState } from "react"

function App(){
  const[question, setQuestion] = useState("")

  async function sendMessage(){
    const response = await fetch("http://127.0.0.1:8000/chat",{
      method: "POST",
      headers: {
        "Content-type": "applicqtion/json"
      },
      body: JSON.stringify({
        question: question
      })
      })
      const data = await response.json()
      console.log(data)
    
  
  }
  return(
    <div>
      <h1>RAG Chatbot</h1>
      <p>Ask me something about the handbook</p>

      <input type="text" 
      value={question}
      onChange={(e)=> setQuestion(e.target.value)}
       />

    <button onClick={sendMessage}>
        send
      </button>
    </div>
  )
}

export default App