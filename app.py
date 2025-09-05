import gradio as gr
import torch
import scipy
from transformers import VitsModel, AutoTokenizer
import tempfile
import os

model = VitsModel.from_pretrained("facebook/mms-tts-sqi")
tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-sqi")


def text_to_speech(text):
    """
    Convert input text to speech using MMS TTS model
    """
    if not text.strip():
        return None

    # Tokenize the input text
    inputs = tokenizer(text, return_tensors="pt")

    # Generate speech
    with torch.no_grad():
        output = model(**inputs).waveform

    # Save to temporary file
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")

    # Convert tensor to numpy and squeeze dimensions
    waveform = output.squeeze().cpu().numpy()

    # Write to wav file
    scipy.io.wavfile.write(
        temp_file.name,
        rate=model.config.sampling_rate,
        data=waveform
    )

    return temp_file.name


with gr.Blocks(title="MMS TTS Albanian Speech Synthesis") as demo:
    gr.Markdown("# Albanian Text-to-Speech with MMS TTS")
    gr.Markdown("Enter Albanian text below and click 'Generate Speech' to convert it to audio.")

    with gr.Row():
        with gr.Column():
            text_input = gr.Textbox(
                label="Albanian Text",
                placeholder="Shkruani tekst në gjuhën shqipe...",
                lines=3
            )
            generate_btn = gr.Button("Generate Speech", variant="primary")

        with gr.Column():
            audio_output = gr.Audio(
                label="Generated Speech",
                type="filepath"
            )

    generate_btn.click(
        fn=text_to_speech,
        inputs=text_input,
        outputs=audio_output
    )

    gr.Examples(
        examples=[
            ["Mirëdita, si jeni sot?"],
            ["Unë jam një model i inteligjencës artificiale."],
            ["Faleminderit për përdorimin e këtij aplikacioni."]
        ],
        inputs=text_input
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
