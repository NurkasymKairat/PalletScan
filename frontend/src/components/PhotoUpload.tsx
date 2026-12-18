import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';

interface PhotoUploadProps {
  file: File | null;
  previewUrl: string | null;
  disabled?: boolean;
  onFileSelect: (file: File) => void;
  onFileError: (message: string) => void;
  onClear: () => void;
}

const ACCEPTED_EXTENSIONS = /\.(jpe?g|png|webp|bmp|gif)$/i;

export function isImageFile(file: File): boolean {
  if (file.type) {
    return file.type.startsWith('image/');
  }
  return ACCEPTED_EXTENSIONS.test(file.name);
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function PhotoUpload({
  file,
  previewUrl,
  disabled = false,
  onFileSelect,
  onFileError,
  onClear,
}: PhotoUploadProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleCandidateFile = (candidate: File | undefined) => {
    if (!candidate) return;
    if (/\.(heic|heif)$/i.test(candidate.name) || /image\/hei[cf]/i.test(candidate.type)) {
      onFileError(
        'HEIC/HEIF photos are not supported. Please export the photo as JPEG (on iPhone: Settings > Camera > Formats > Most Compatible).',
      );
      return;
    }
    if (!isImageFile(candidate)) {
      onFileError('Selected file is not an image. Please upload a JPEG or PNG photo.');
      return;
    }
    if (candidate.size > 15 * 1024 * 1024) {
      onFileError('Image is larger than 15 MB. Please upload a smaller photo.');
      return;
    }
    onFileSelect(candidate);
  };

  const handleInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    handleCandidateFile(e.target.files?.[0]);
    e.target.value = '';
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!disabled) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    handleCandidateFile(e.dataTransfer.files?.[0]);
  };

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <label
          htmlFor="pallet-photo-input"
          className="block text-sm font-medium text-slate-700"
        >
          Pallet stack photo <span className="text-rose-600">*</span>
        </label>
        {file && (
          <button
            type="button"
            onClick={onClear}
            disabled={disabled}
            className="whitespace-nowrap text-xs font-medium text-slate-600 hover:text-rose-700 disabled:opacity-50"
          >
            Remove photo
          </button>
        )}
      </div>

      <div
        data-testid="photo-dropzone"
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`relative rounded-xl border-2 border-dashed p-4 transition-colors focus-within:ring-2 focus-within:ring-blue-500/40 ${
          isDragging
            ? 'border-blue-500 bg-blue-50'
            : 'border-slate-300 bg-slate-50/70 hover:border-slate-400'
        }`}
      >
        <input
          ref={inputRef}
          id="pallet-photo-input"
          type="file"
          accept="image/*"
          disabled={disabled}
          onChange={handleInputChange}
          className="sr-only"
        />

        {previewUrl && file ? (
          <div className="space-y-3">
            <div className="overflow-hidden rounded-lg border border-slate-200 bg-slate-900/5">
              <img
                src={previewUrl}
                alt="Selected pallet stack preview"
                className="max-h-64 w-full object-contain mx-auto"
              />
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
              <span className="truncate font-medium" title={file.name}>
                {file.name} ({formatFileSize(file.size)})
              </span>
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                disabled={disabled}
                className="rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
              >
                Change photo
              </button>
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center py-6 text-center">
            <svg
              className="mb-2 h-9 w-9 text-slate-400"
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
              aria-hidden="true"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={1.5}
                d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"
              />
            </svg>
            <p className="text-sm font-medium text-slate-700">
              Drag and drop a side-view photo here
            </p>
            <p className="mt-1 text-xs text-slate-500">
              JPEG or PNG, up to 15 MB
            </p>
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              disabled={disabled}
              className="mt-3 rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-sm font-medium text-slate-700 shadow-sm hover:bg-slate-100 disabled:opacity-50"
            >
              Choose photo
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
