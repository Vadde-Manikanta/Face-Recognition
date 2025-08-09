import React, { useState } from 'react';
import './App.css';

function App() {
  const [status, setStatus] = useState('Click to start recognition');
  const [recognizedFace, setRecognizedFace] = useState('');

  const handleRecognize = async () => {
    setStatus('⏳ Recognizing...');
    setRecognizedFace('');

    try {
      const response = await fetch('http://127.0.0.1:5000/recognize');
      const data = await response.json();

      if (data.status === 'success') {
        setStatus('✅ Recognition completed');
        setRecognizedFace(data.result);
      } else {
        setStatus('❌ Recognition failed');
      }
    } catch (error) {
      setStatus('🚫 Error connecting to backend');
      console.error(error);
    }
  };

  return (
    <div className="container">
      <h1>🎥 Face Recognition System</h1>
      <button onClick={handleRecognize} className="button">
        Start Recognition
      </button>
      <p className="status">{status}</p>
      {recognizedFace && <p className="result">👤 Recognized: {recognizedFace}</p>}
    </div>
  );
}

export default App;
