"""
File Handler Utility
Manages temporary file uploads and cleanup.
"""

from pathlib import Path
from fastapi import UploadFile, HTTPException
from typing import Tuple, Optional
import aiofiles
import os
import uuid
from loguru import logger

from backend.config import settings


class FileHandler:
    """Handles file uploads and temporary storage."""
    
    def __init__(self):
        self.upload_dir = Path(settings.UPLOAD_DIR)
        self.upload_dir.mkdir(exist_ok=True)
    
    async def save_upload(
        self, 
        file: UploadFile, 
        prefix: str = "upload"
    ) -> Path:
        """Save uploaded file to temp directory.
        
        Args:
            file: FastAPI UploadFile object
            prefix: Filename prefix (e.g., 'face', 'audio')
            
        Returns:
            Path to saved file
            
        Raises:
            HTTPException: If file validation fails
        """
        # Validate file size
        content = await file.read()
        file_size = len(content)
        
        if file_size > settings.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Max size: {settings.MAX_FILE_SIZE / 1_000_000}MB"
            )
        
        # Generate unique filename
        unique_id = uuid.uuid4().hex[:8]
        extension = Path(file.filename).suffix
        filename = f"{prefix}_{unique_id}{extension}"
        filepath = self.upload_dir / filename
        
        # Save file
        try:
            async with aiofiles.open(filepath, 'wb') as f:
                await f.write(content)
            
            logger.info(f"Saved upload: {filepath} ({file_size} bytes)")
            return filepath
            
        except Exception as e:
            logger.error(f"Failed to save file: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Failed to save file: {str(e)}"
            )
    
    async def save_face_and_audio(
        self,
        face_file: Optional[UploadFile],
        audio_file: Optional[UploadFile]
    ) -> Tuple[Optional[Path], Optional[Path]]:
        """Save both face and audio files.
        
        Returns:
            Tuple of (face_path, audio_path)
        """
        face_path = None
        audio_path = None
        
        try:
            if face_file:
                self._validate_image(face_file)
                face_path = await self.save_upload(face_file, prefix="face")
            
            if audio_file:
                self._validate_audio(audio_file)
                audio_path = await self.save_upload(audio_file, prefix="audio")
            
            return face_path, audio_path
            
        except Exception as e:
            # Cleanup on error
            if face_path and face_path.exists():
                face_path.unlink()
            if audio_path and audio_path.exists():
                audio_path.unlink()
            raise
    
    def _validate_image(self, file: UploadFile):
        """Validate image file type."""
        if file.content_type not in settings.ALLOWED_IMAGE_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image type. Allowed: {settings.ALLOWED_IMAGE_TYPES}"
            )
    
    def _validate_audio(self, file: UploadFile):
        """Validate audio file type."""
        if file.content_type not in settings.ALLOWED_AUDIO_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid audio type. Allowed: {settings.ALLOWED_AUDIO_TYPES}"
            )
    
    @staticmethod
    def cleanup(filepath: Optional[Path]):
        """Delete temporary file."""
        if filepath and filepath.exists():
            try:
                filepath.unlink()
                logger.debug(f"Cleaned up: {filepath}")
            except Exception as e:
                logger.warning(f"Failed to cleanup {filepath}: {e}")
    
    @staticmethod
    def cleanup_multiple(*filepaths: Optional[Path]):
        """Delete multiple temporary files."""
        for filepath in filepaths:
            FileHandler.cleanup(filepath)


# Global instance
file_handler = FileHandler()