"""
Documents API - File Upload, List, Delete
Files are stored in ./documents/, embedded into the Hybrid Vector Store (in-memory + JSON),
AND their metadata is persisted to the PostgreSQL uploaded_documents table.
"""
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import text

from app.rag.ingestion import ingestion_service
from app.database.postgres import get_db_session
from app.guardrails.exceptions import GuardrailError
from app.guardrails.input_guard import input_guard
from app.guardrails.rag_guard import rag_guard
from app.utils.logging import logger

router = APIRouter(prefix="/documents", tags=["Documents"])

MAX_DOCUMENTS = 30
MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB


async def _upsert_doc_in_db(filename: str, size: int, chunks: int, ext: str):
    """Persist or update document metadata in PostgreSQL."""
    try:
        async with get_db_session() as db:
            await db.execute(
                text("""
                    INSERT INTO uploaded_documents (filename, size_bytes, chunks_count, extension)
                    VALUES (:filename, :size, :chunks, :ext)
                    ON CONFLICT (filename) DO UPDATE
                        SET size_bytes = EXCLUDED.size_bytes,
                            chunks_count = EXCLUDED.chunks_count,
                            extension = EXCLUDED.extension,
                            uploaded_at = NOW()
                """),
                {"filename": filename, "size": size, "chunks": chunks, "ext": ext},
            )
    except Exception as e:
        logger.warning(f"Could not persist document metadata to DB: {e}")


async def _delete_doc_from_db(filename: str):
    """Remove document metadata from PostgreSQL."""
    try:
        async with get_db_session() as db:
            await db.execute(
                text("DELETE FROM uploaded_documents WHERE filename = :filename"),
                {"filename": filename},
            )
    except Exception as e:
        logger.warning(f"Could not delete document metadata from DB: {e}")


async def _list_docs_from_db():
    """List documents from PostgreSQL (fallback to filesystem if DB unavailable)."""
    try:
        async with get_db_session() as db:
            result = await db.execute(
                text("SELECT filename, size_bytes, chunks_count, extension, uploaded_at FROM uploaded_documents ORDER BY uploaded_at DESC")
            )
            rows = result.fetchall()
            return [
                {
                    "filename": r.filename,
                    "size": r.size_bytes,
                    "chunks": r.chunks_count,
                    "extension": r.extension,
                    "uploaded_at": str(r.uploaded_at),
                }
                for r in rows
            ]
    except Exception as e:
        logger.warning(f"Could not fetch documents from DB, falling back to filesystem: {e}")
        return None


@router.post("/upload")
async def upload_document(http_request: Request, file: UploadFile = File(...)):
    """Upload and index a document (PDF, DOCX, TXT, MD, CSV) into the Hybrid RAG engine."""
    user_role = http_request.headers.get("X-User-Role", "user")
    user_id = http_request.headers.get("X-User-Id")

    # 0. Pre-ingestion Guardrail Validation (filename, extension, MIME type)
    try:
        input_guard.validate_upload(
            filename=file.filename or "",
            content_type=file.content_type,
            user_role=user_role,
        )
    except GuardrailError as exc:
        return JSONResponse(status_code=exc.http_status, content=exc.to_safe_dict())

    # 1. Check maximum files limit
    existing_docs = ingestion_service.list_documents()
    is_new_file = not any(d["filename"] == file.filename for d in existing_docs)
    if len(existing_docs) >= MAX_DOCUMENTS and is_new_file:
        raise HTTPException(
            status_code=400,
            detail=f"Storage limit reached: Maximum of {MAX_DOCUMENTS} documents allowed. Please delete an existing file."
        )

    try:
        temp_dir = Path("./data/temp_uploads")
        temp_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename).name
        temp_file = temp_dir / safe_name

        # 2. Check file size & sample bytes during write
        total_size = 0
        first_chunk_sample = b""
        with open(temp_file, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):  # 1MB chunks
                if not first_chunk_sample:
                    first_chunk_sample = chunk[:8192]
                total_size += len(chunk)
                if total_size > MAX_FILE_SIZE_BYTES:
                    buffer.close()
                    if temp_file.exists():
                        temp_file.unlink()
                    raise HTTPException(
                        status_code=400,
                        detail="File size exceeds the maximum limit of 500 MB."
                    )
                buffer.write(chunk)

        # Post-read metadata & size guardrail check
        try:
            input_guard.validate_upload(
                filename=safe_name,
                content_type=file.content_type,
                file_size_bytes=total_size,
                sample_bytes=first_chunk_sample,
                user_role=user_role,
            )
        except GuardrailError as exc:
            if temp_file.exists():
                temp_file.unlink()
            return JSONResponse(status_code=exc.http_status, content=exc.to_safe_dict())

        result = await ingestion_service.ingest_file(str(temp_file), filename=safe_name)

        if user_id:
            rag_guard.register_document_acl(safe_name, owner_id=user_id, is_public=True)

        # 3. Persist metadata to PostgreSQL
        ext = Path(safe_name).suffix.lower().replace(".", "")
        await _upsert_doc_in_db(
            filename=result["filename"],
            size=result["size"],
            chunks=result["chunks_count"],
            ext=ext,
        )

        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to upload and ingest document: {e}")
        raise HTTPException(status_code=500, detail="Failed to upload and ingest document.")


@router.get("")
async def list_documents(http_request: Request):
    """List all indexed documents in the knowledge base (filtered by document ACL)."""
    user_role = http_request.headers.get("X-User-Role", "user")
    user_id = http_request.headers.get("X-User-Id")

    # Try DB first, fall back to filesystem
    db_docs = await _list_docs_from_db()
    if db_docs is not None:
        docs = db_docs
    else:
        docs = ingestion_service.list_documents()

    accessible_docs = [
        d for d in docs
        if rag_guard.is_document_accessible(d["filename"], user_id=user_id, user_role=user_role)
    ]

    return {
        "documents": accessible_docs,
        "total_count": len(accessible_docs),
        "max_limit": MAX_DOCUMENTS,
        "max_size_mb": 500
    }


@router.delete("/{filename}")
async def delete_document(filename: str):
    """Delete a document and purge its vector embeddings and keyword index."""
    try:
        res = ingestion_service.delete_document(filename)
        await _delete_doc_from_db(filename)
        return res
    except Exception as e:
        logger.error(f"Error deleting document {filename}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/file/{filename}")
async def get_document_file(filename: str, http_request: Request):
    """Serve a document file so the user can inspect and verify it directly."""
    from app.guardrails.user_messages import SecurityStatus, build_security_response

    user_role = http_request.headers.get("X-User-Role", "user")
    user_id = http_request.headers.get("X-User-Id")

    safe_name = Path(filename).name
    if safe_name != filename or not rag_guard.is_document_accessible(safe_name, user_id=user_id, user_role=user_role):
        denied = build_security_response(category="rag_security", status=SecurityStatus.ACCESS_DENIED)
        return JSONResponse(status_code=403, content=denied.model_dump())

    doc_path = Path("./documents") / safe_name
    if not doc_path.exists():
        raise HTTPException(status_code=404, detail="Document file not found.")
    media_type = "application/pdf" if safe_name.lower().endswith(".pdf") else "text/plain"
    return FileResponse(path=str(doc_path), filename=safe_name, media_type=media_type)
