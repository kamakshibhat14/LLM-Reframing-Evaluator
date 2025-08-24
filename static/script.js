// filepath: c:\LLM-Reframing-Project\frontend\static\script.js
async function reframe() {
    const inputText = document.getElementById("inputText").value;
  
    if (!inputText.trim()) {
      alert("Please enter a sentence to reframe.");
      return;
    }
  
    try {
      const response = await fetch("http://127.0.0.1:5000/reframe", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text: inputText }),
      });
  
      if (response.ok) {
        const data = await response.json();
        document.getElementById("outputText").innerText = data.reframed;
      } else {
        document.getElementById("outputText").innerText =
          "Error: Could not reframe the sentence.";
      }
    } catch (error) {
      console.error("Error:", error);
      document.getElementById("outputText").innerText =
        "Error: Could not connect to the server.";
    }
  }