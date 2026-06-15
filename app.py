import gradio as gr
from query import ask_unofficial_guide

def handle_query(question):
    # Call your working RAG backend
    result = ask_unofficial_guide(question)
    
    # Format the sources list neatly for the UI
    sources_text = "\n".join(f"📄 {source}" for source in result["sources"])
    return result["answer"], sources_text

# Build the Gradio Web UI Layout
with gr.Blocks(title="The Unofficial GMU CS Guide") as demo:
    gr.Markdown("# 🎓 The Unofficial GMU CS Guide")
    gr.Markdown("Ask real questions about upper-level CS courses, professors, and campus life.")
    
    with gr.Row():
        with gr.Column():
            inp = gr.Textbox(label="Your Question", placeholder="e.g., What is the warning for CS 112?")
            btn = gr.Button("Search Guide", variant="primary")
        
        with gr.Column():
            answer = gr.Textbox(label="AI Answer (Grounded Context Only)", lines=6)
            sources = gr.Textbox(label="Retrieved From Source Files", lines=3)
            
    # Connect the button click and enter key to your RAG system
    btn.click(handle_query, inputs=inp, outputs=[answer, sources])
    inp.submit(handle_query, inputs=inp, outputs=[answer, sources])

if __name__ == "__main__":
    print("🚀 Launching the Unofficial Guide Web Interface...")
    demo.launch()