"""
Meeting Audio Summarizer

Workflow:
1. Transcribe audio using Groq Whisper.
2. Split large transcripts into manageable chunks.
3. Summarize each chunk independently.
4. Generate a final consolidated report containing:
   - Executive Summary
   - Key Discussion Points
   - Decisions Taken
   - Action Items

Requirements:
pip install groq langchain langchain-groq
"""

from groq import Groq
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

AUDIO_FILE = "audio_files/Council_Meeting.mp3"
TRANSCRIPTION_MODEL = "whisper-large-v3"
SUMMARY_MODEL = "llama-3.3-70b-versatile"
CHUNK_SIZE = 8000
CHUNK_OVERLAP = 500


def transcribe_audio(file_path: str) -> str:
    """
    Transcribe audio file using Groq Whisper.

    Args:
        file_path: Path to audio file.

    Returns:
        Complete transcript text.
    """
    client = Groq()

    print("Transcribing audio...")

    with open(file_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model=TRANSCRIPTION_MODEL,
            file=audio_file
        )

    print("Transcription completed.")

    return response.text


def split_transcript(transcript: str) -> list[str]:
    """
    Split transcript into chunks to avoid LLM context limits.

    Args:
        transcript: Full transcript.

    Returns:
        List of transcript chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    return splitter.split_text(transcript)


def get_llm() -> ChatGroq:
    """
    Create and return LLM instance.
    """
    return ChatGroq(
        model=SUMMARY_MODEL,
        temperature=0
    )


def summarize_chunk(chunk: str, llm: ChatGroq) -> str:
    """
    Summarize a single transcript chunk.

    Args:
        chunk: Transcript chunk.
        llm: ChatGroq model instance.

    Returns:
        Chunk summary.
    """

    prompt = ChatPromptTemplate.from_template(
        """
        Analyze the meeting transcript section below.

        Extract:
        - Important discussion points
        - Decisions made
        - Action items
        - Risks or concerns mentioned

        Transcript:
        {transcript}
        """
    )

    chain = prompt | llm

    response = chain.invoke(
        {"transcript": chunk}
    )

    return response.content


def generate_final_report(
        chunk_summaries: list[str],
        llm: ChatGroq
) -> str:
    """
    Create final meeting report from all chunk summaries.

    Args:
        chunk_summaries: Summaries generated from chunks.
        llm: ChatGroq model.

    Returns:
        Final formatted report.
    """

    combined_summary = "\n\n".join(chunk_summaries)

    prompt = ChatPromptTemplate.from_template(
        """
        You are an expert meeting analyst.

        Using the collected meeting summaries below,
        generate a professional report.

        Include:

        # Executive Summary

        # Key Discussion Points

        # Decisions Taken

        # Action Items
        (Include owner/person responsible if mentioned)

        # Risks / Open Issues

        Meeting Summaries:
        {summaries}
        """
    )

    chain = prompt | llm

    response = chain.invoke(
        {"summaries": combined_summary}
    )

    return response.content


def main():
    """
    Main execution flow.
    """

    try:
        transcript = transcribe_audio(AUDIO_FILE)

        print("\nTranscript Length:", len(transcript), "characters")

        chunks = split_transcript(transcript)

        print(f"Transcript split into {len(chunks)} chunk(s).")

        llm = get_llm()

        chunk_summaries = []

        for index, chunk in enumerate(chunks, start=1):
            print(f"Summarizing chunk {index}/{len(chunks)}...")

            summary = summarize_chunk(
                chunk=chunk,
                llm=llm
            )

            chunk_summaries.append(summary)

        print("Generating final meeting report...")

        final_report = generate_final_report(
            chunk_summaries=chunk_summaries,
            llm=llm
        )
        output_file = "meeting_summary.txt"

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(final_report)

        print(f"\nReport saved to: {output_file}")

        print("\n==============================")
        print("FINAL MEETING REPORT")
        print("==============================\n")
        print(final_report)

    except FileNotFoundError:
        print(f"Audio file not found: {AUDIO_FILE}")

    except Exception as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
