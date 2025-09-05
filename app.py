import gradio as gr
import torch
import scipy
from transformers import VitsModel, AutoTokenizer
import tempfile
import os
import argparse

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


# Create Gradio interface
def create_interface():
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

        # Connect the function
        generate_btn.click(
            fn=text_to_speech,
            inputs=text_input,
            outputs=audio_output
        )

        # Examples
        gr.Examples(
            examples=[
                ["Mirëdita, si jeni sot?"],
                ["Unë jam një model i inteligjencës artificiale."],
                ["Faleminderit për përdorimin e këtij aplikacioni."],
                ["Shqipëria është një vend i bukur në Ballkan."],
                ["Gjuha shqipe është një gjuhë e lashtë indoevropiane."]
            ],
            inputs=text_input
        )

    return demo

def main():
    parser = argparse.ArgumentParser(description='MMS TTS Albanian Speech Synthesis Demo')
    parser.add_argument('--server_name', type=str, default="0.0.0.0", help='Gradio server host')
    parser.add_argument('--server_port', type=int, default=7860, help='Gradio server port')
    parser.add_argument('--root_path', type=str, default=None, help='Gradio root path')
    parser.add_argument('--share', action='store_true', help='Enable Gradio sharing')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')

    args = parser.parse_args()

    # Create the interface
    demo = create_interface()

    # Launch configuration
    launch_kwargs = {
        "server_name": args.server_name,
        "server_port": args.server_port,
        "share": args.share,
        "debug": args.debug
    }

    # Add root_path if specified
    if args.root_path:
        launch_kwargs["root_path"] = args.root_path

    print(f"Starting MMS TTS Albanian Demo...")
    print(f"Server: {args.server_name}:{args.server_port}")
    if args.root_path:
        print(f"Root path: {args.root_path}")

    # Launch the demo
    demo.launch(**launch_kwargs)

if __name__ == "__main__":
    main()
