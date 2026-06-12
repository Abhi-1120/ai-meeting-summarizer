"""
Meeting Audio Summarizer using Groq

Pipeline:
1. Transcribe audio (Whisper)
2. Split transcript into chunks (for long meetings)
3. Summarize each chunk
4. Generate final consolidated report
"""

from groq import Groq
from groq.types.chat import (
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)
import math

AUDIO_FILE = "audio_files/Council_Meeting.mp3"

TRANSCRIPTION_MODEL = "whisper-large-v3"
SUMMARY_MODEL = "llama-3.3-70b-versatile"

CHUNK_SIZE = 6000  # characters per chunk (safe for LLM context)
OUTPUT_FILE = "meeting_summary.txt"

client = Groq()


def transcribe_audio(file_path: str) -> str:
    """
    Convert audio to text using Groq Whisper.
    """
    print("Transcribing audio...")

    with open(file_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            file=audio_file,
            model=TRANSCRIPTION_MODEL,
            response_format="text",
            temperature=0.0,
        )

    print("Transcription completed.")
    return transcript.text


def split_transcript(transcript: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """
    Split long transcript into smaller chunks.

    Why?
    - Avoid LLM context overflow
    - Improve summarization quality
    - Reduce hallucination in long inputs
    """

    chunks = []
    total_length = len(transcript)
    num_chunks = math.ceil(total_length / chunk_size)

    print(f"Splitting transcript into {num_chunks} chunk(s)...")

    for i in range(0, total_length, chunk_size):
        chunk = transcript[i:i + chunk_size]
        chunks.append(chunk)

    return chunks


def summarize_chunk(chunk: str, index: int) -> str:
    """
    Summarize a single transcript chunk.
    """

    messages = [
        ChatCompletionSystemMessageParam(
            role="system",
            content="You are an expert meeting assistant that extracts structured insights."
        ),
        ChatCompletionUserMessageParam(
            role="user",
            content=f"""
            Summarize this part of a meeting.
            
            Extract:
            - Key discussion points
            - Decisions
            - Action items
            - Risks/issues
            
            Transcript chunk {index}:
            {chunk}
            """
        ),
    ]

    response = client.chat.completions.create(
        model=SUMMARY_MODEL,
        messages=messages,
        temperature=0.2,
    )

    return response.choices[0].message.content


def generate_final_summary(chunk_summaries: list[str]) -> str:
    """
    Merge all chunk summaries into a final structured report.
    """

    combined = "\n\n".join(chunk_summaries)

    messages = [
        ChatCompletionSystemMessageParam(
            role="system",
            content="You are a senior executive assistant preparing official meeting minutes."
        ),
        ChatCompletionUserMessageParam(
            role="user",
            content=f"""
            Combine the following chunk summaries into a single professional report.
            Format:

            1. Executive Summary
            2. Key Discussion Points
            3. Decisions Taken
            4. Action Items
            5. Risks / Open Issues
            
            Chunk Summaries:
            {combined}
            """
        ),
    ]

    response = client.chat.completions.create(
        model=SUMMARY_MODEL,
        messages=messages,
        temperature=0.2,
    )

    return response.choices[0].message.content


def save_output(text: str, file_path: str) -> None:
    """Save final report to file."""
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(text)


def main() -> None:
    try:
        transcript = transcribe_audio(AUDIO_FILE)

        print("\n=== Transcript Preview ===\n")
        print(transcript[:1000], "...\n")

        chunks = split_transcript(transcript)

        chunk_summaries = []

        for i, chunk in enumerate(chunks, start=1):
            print(f"Summarizing chunk {i}/{len(chunks)}...")
            summary = summarize_chunk(chunk, i)
            chunk_summaries.append(summary)

        print("Generating final consolidated report...")
        final_summary = generate_final_summary(chunk_summaries)

        save_output(final_summary, OUTPUT_FILE)

        print("\n=== FINAL MEETING SUMMARY ===\n")
        print(final_summary)

        print(f"\nSaved to: {OUTPUT_FILE}")

    except FileNotFoundError:
        print(f"Audio file not found: {AUDIO_FILE}")

    except Exception as e:
        print(f"Error occurred: {e}")


if __name__ == "__main__":
    main()
