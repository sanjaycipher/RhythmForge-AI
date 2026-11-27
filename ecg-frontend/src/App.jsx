import React, { useState, useRef } from 'react';
import {
  Container,
  Box,
  Typography,
  Card,
  CardContent,
  Button,
  Grid,
  CircularProgress,
  Alert,
  Paper,
  Stack,
  Chip,
  Divider,
  IconButton,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
} from '@mui/material';
import MonitorHeartIcon from '@mui/icons-material/MonitorHeart';
import CloudUploadIcon from '@mui/icons-material/CloudUpload';
import CloseIcon from '@mui/icons-material/Close';
import ReplayIcon from '@mui/icons-material/Replay';
import ImageIcon from '@mui/icons-material/Image';
import FavoriteIcon from '@mui/icons-material/Favorite';
import TimelineIcon from '@mui/icons-material/Timeline';
import SpeedIcon from '@mui/icons-material/Speed';
import AccessTimeIcon from '@mui/icons-material/AccessTime';
import DownloadIcon from '@mui/icons-material/Download';
import FullscreenIcon from '@mui/icons-material/Fullscreen';
import LayersIcon from '@mui/icons-material/Layers';
import AutoAwesomeIcon from '@mui/icons-material/AutoAwesome';
import { analyzeBatchECG } from './api/client';

export default function App() {
  const [files, setFiles] = useState([]);
  const [isDragging, setIsDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [batchResults, setBatchResults] = useState([]);

  // Full-Screen Zoom modal state
  const [zoomItem, setZoomItem] = useState(null);

  const fileInputRef = useRef(null);

  const runBatchAnalysis = async (selectedFiles) => {
    if (!selectedFiles || selectedFiles.length === 0) return;
    setBatchResults([]);
    setZoomItem(null);
    setLoading(true);
    setError(null);
    try {
      const data = await analyzeBatchECG(selectedFiles);
      setBatchResults(data.results || []);
    } catch (err) {
      const message =
        err.response?.data?.detail ||
        err.message ||
        'Failed to analyze ECG batch. Ensure the backend is running on port 8000.';
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  const processSelectedFiles = (fileList) => {
    const validExtensions = /\.(png|jpe?g|bmp|webp|pdf)$/i;
    const incoming = Array.from(fileList).filter((f) => validExtensions.test(f.name));
    if (incoming.length === 0) {
      setError('Please upload ECG rhythm strip images in PNG, JPG, or PDF format.');
      return;
    }
    setBatchResults([]);
    setZoomItem(null);
    setFiles(incoming);
    setError(null);
    // Instant auto-analysis on drop/select
    runBatchAnalysis(incoming);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      processSelectedFiles(e.dataTransfer.files);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      processSelectedFiles(e.target.files);
    }
  };

  const handleRemoveFile = (indexToRemove, e) => {
    e.stopPropagation();
    const updated = files.filter((_, idx) => idx !== indexToRemove);
    setFiles(updated);
    if (updated.length === 0) {
      setBatchResults([]);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleClearBatch = () => {
    setFiles([]);
    setBatchResults([]);
    setError(null);
    setZoomItem(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const getSeverityBadge = (severity) => {
    switch (severity) {
      case 'critical':
        return { label: 'CRITICAL ARRHYTHMIA', color: '#D32F2F', bg: '#FFEBEE' };
      case 'abnormal':
        return { label: 'ABNORMAL RHYTHM', color: '#D32F2F', bg: '#FFEBEE' };
      case 'warning':
        return { label: 'BORDERLINE / MONITOR', color: '#ED6C02', bg: '#FFF3E0' };
      case 'normal':
      default:
        return { label: 'NORMAL PHYSIOLOGY', color: '#008000', bg: '#E8F5E9' };
    }
  };

  const getSQIValue = (analysis) => {
    const info = analysis?.debug_info?.lead_isolation_info;
    if (info) {
      const match = info.match(/SQI[:=]\s*([0-9.]+)/i);
      if (match) return parseFloat(match[1]);
    }
    return null;
  };

  const toDataUri = (b64) => {
    if (!b64) return null;
    return b64.startsWith('data:image') ? b64 : `data:image/png;base64,${b64}`;
  };

  const handleDownloadPreview = (filename, analysis) => {
    const uri = toDataUri(analysis?.annotated_preview_base64);
    if (!uri) return;
    const safeDiag = (analysis.primary_diagnosis || 'Findings').replace(/[^a-zA-Z0-9_-]/g, '_');
    const link = document.createElement('a');
    link.href = uri;
    link.download = `ECG_AI_${filename}_${safeDiag}.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const isBusy = loading;

  return (
    <Box
      sx={{
        minHeight: '100vh',
        bgcolor: '#FFFFFF',
        color: '#000000',
        py: { xs: 3, md: 5 },
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      <Container maxWidth="xl" sx={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
        {/* Top Header Section */}
        <Box sx={{ textAlign: 'center', mb: 4 }}>
          <Stack direction="row" spacing={1.5} justifyContent="center" alignItems="center" sx={{ mb: 1 }}>
            <MonitorHeartIcon sx={{ fontSize: 44, color: '#008000' }} />
            <Typography
              variant="h3"
              component="h1"
              sx={{ color: '#008000', fontWeight: 800, letterSpacing: '-0.5px' }}
            >
              RhythmForge-AI Analyzer
            </Typography>
          </Stack>
          <Typography variant="subtitle1" sx={{ color: '#555555', fontWeight: 500 }}>
            Multi-Strip Batch ECG Digitizer &amp; PhysioNet XGBoost Differential Consensus Engine
          </Typography>
        </Box>

        {/* Error Alert */}
        {error && (
          <Alert
            severity="error"
            variant="filled"
            onClose={() => setError(null)}
            sx={{ mb: 3, borderRadius: 2, fontWeight: 500 }}
          >
            {error}
          </Alert>
        )}

        {/* Multi-File Dropzone */}
        <Paper
          elevation={0}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => !isBusy && fileInputRef.current?.click()}
          sx={{
            p: { xs: 3, md: 3.5 },
            mt: 1.5,
            mb: 2.5,
            border: '2px dashed',
            borderColor: isDragging ? '#008000' : files.length > 0 ? '#008000' : '#CCCCCC',
            borderRadius: 3,
            bgcolor: isDragging ? '#F1F8F1' : files.length > 0 ? '#F9FBF9' : '#FFFFFF',
            cursor: isBusy ? 'not-allowed' : 'pointer',
            textAlign: 'center',
            transition: 'all 0.2s ease-in-out',
            '&:hover': {
              borderColor: '#008000',
              bgcolor: '#F9FBF9',
            },
          }}
        >
          <input
            type="file"
            multiple
            ref={fileInputRef}
            onChange={handleFileChange}
            accept="image/png, image/jpeg, image/jpg, image/bmp, image/webp, application/pdf"
            style={{ display: 'none' }}
          />

          <CloudUploadIcon sx={{ fontSize: 44, color: '#008000', mb: 1 }} />
          <Typography variant="h6" sx={{ fontWeight: 700, color: '#000000', mb: 0.5 }}>
            Click or Drag &amp; Drop Multiple ECG Rhythm Strips
          </Typography>
          <Typography variant="body2" sx={{ color: '#666666', mb: files.length > 0 ? 2 : 0 }}>
            Supports batch upload of PNG, JPG, and PDF strips. Auto-analyzes on drop and displays 2 strips per row.
          </Typography>

          {files.length > 0 && (
            <Stack
              direction="row"
              spacing={1}
              flexWrap="wrap"
              justifyContent="center"
              useFlexGap
              sx={{ mt: 1.5 }}
            >
              <Chip
                icon={<LayersIcon />}
                label={`${files.length} Strip${files.length > 1 ? 's' : ''} Queued`}
                color="success"
                sx={{ fontWeight: 700 }}
              />
              {files.map((f, idx) => (
                <Chip
                  key={`${f.name}-${idx}`}
                  icon={<ImageIcon />}
                  label={`${f.name} (${(f.size / 1024).toFixed(0)} KB)`}
                  onDelete={(e) => handleRemoveFile(idx, e)}
                  variant="outlined"
                  sx={{ bgcolor: '#FFFFFF', fontWeight: 600 }}
                />
              ))}
            </Stack>
          )}
        </Paper>

        {/* Batch Action Bar */}
        <Stack direction="row" spacing={2} justifyContent="center" alignItems="center" sx={{ mb: 4 }}>
          <Button
            variant="contained"
            disabled={files.length === 0 || isBusy}
            onClick={() => runBatchAnalysis(files)}
            sx={{
              bgcolor: '#008000',
              color: '#FFFFFF',
              fontWeight: 800,
              fontSize: '1rem',
              py: 1.3,
              px: 4,
              borderRadius: 2,
              textTransform: 'none',
              '&:hover': { bgcolor: '#006600' },
            }}
          >
            {loading ? (
              <Stack direction="row" spacing={1.5} alignItems="center">
                <CircularProgress size={20} sx={{ color: '#FFFFFF' }} />
                <span>Analyzing {files.length} Strip{files.length > 1 ? 's' : ''}...</span>
              </Stack>
            ) : (
              `Analyze All Strips (${files.length})`
            )}
          </Button>

          {(files.length > 0 || batchResults.length > 0) && (
            <Button
              variant="outlined"
              startIcon={<ReplayIcon />}
              disabled={isBusy}
              onClick={handleClearBatch}
              sx={{
                borderColor: '#999999',
                color: '#333333',
                fontWeight: 700,
                py: 1.3,
                px: 3,
                borderRadius: 2,
                textTransform: 'none',
              }}
            >
              Clear Batch
            </Button>
          )}
        </Stack>

        {/* SECTION 3: 1-Row, 2-Column Batch Results Grid */}
        {batchResults.length > 0 && !isBusy && (
          <Grid container spacing={3} sx={{ mb: 5 }}>
            {batchResults.map((item, idx) => {
              if (item.status !== 'success' || !item.analysis) {
                return (
                  <Grid item xs={12} md={6} key={`${item.filename}-${idx}`}>
                    <Alert severity="error" sx={{ borderRadius: 2, height: '100%' }}>
                      <strong>{item.filename}:</strong> {item.error || 'Analysis failed'}
                    </Alert>
                  </Grid>
                );
              }

              const analysis = item.analysis;
              const badge = getSeverityBadge(analysis.severity);
              const m = analysis.metrics || {};
              const sqiVal = getSQIValue(analysis);
              const previewUri = toDataUri(analysis.annotated_preview_base64);
              const differentials = analysis.differential_diagnoses || [];

              return (
                <Grid item xs={12} md={6} key={`${item.filename}-${idx}`}>
                  <Card
                    sx={{
                      borderRadius: 3,
                      border: `2px solid ${badge.color}`,
                      bgcolor: '#FFFFFF',
                      height: '100%',
                      display: 'flex',
                      flexDirection: 'column',
                      overflow: 'hidden',
                      boxShadow: '0 6px 20px rgba(0,0,0,0.06)',
                    }}
                  >
                    {/* Card Header: Filename + Severity + Primary ML Diagnosis */}
                    <Box
                      sx={{
                        bgcolor: badge.bg,
                        borderBottom: `1px solid ${badge.color}`,
                        px: 2.5,
                        py: 1.5,
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: 1,
                        flexWrap: 'wrap',
                      }}
                    >
                      <Stack direction="row" spacing={1} alignItems="center">
                        <ImageIcon sx={{ color: badge.color, fontSize: 20 }} />
                        <Typography variant="subtitle2" sx={{ fontWeight: 800, color: '#111827' }}>
                          {item.filename}
                        </Typography>
                      </Stack>
                      <Chip
                        label={badge.label}
                        size="small"
                        sx={{
                          bgcolor: badge.color,
                          color: '#FFFFFF',
                          fontWeight: 800,
                          fontSize: '0.70rem',
                        }}
                      />
                    </Box>

                    <CardContent sx={{ p: 2.5, flex: 1, display: 'flex', flexDirection: 'column', gap: 2 }}>
                      {/* Primary ML Diagnosis & Confidence */}
                      <Box>
                        <Typography variant="overline" sx={{ color: '#666666', fontWeight: 700, letterSpacing: 1 }}>
                          ML PRIMARY DIAGNOSIS
                        </Typography>
                        <Stack direction="row" alignItems="baseline" justifyContent="space-between" spacing={1} flexWrap="wrap">
                          <Typography variant="h5" sx={{ fontWeight: 900, color: badge.color }}>
                            {analysis.primary_diagnosis}
                          </Typography>
                          <Chip
                            icon={<AutoAwesomeIcon sx={{ fontSize: 16 }} />}
                            label={`${analysis.confidence_percent}% Confidence`}
                            size="small"
                            sx={{
                              bgcolor: '#1A237E',
                              color: '#FFFFFF',
                              fontWeight: 800,
                            }}
                          />
                        </Stack>
                      </Box>

                      {/* Key Metrics Row */}
                      <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
                        <Chip
                          icon={<FavoriteIcon sx={{ fontSize: 15, color: '#D32F2F' }} />}
                          label={`HR: ${m.heart_rate_bpm ?? 'N/A'} bpm`}
                          size="small"
                          variant="outlined"
                          sx={{ fontWeight: 700 }}
                        />
                        <Chip
                          icon={<TimelineIcon sx={{ fontSize: 15, color: '#1565C0' }} />}
                          label={`QRS: ${m.qrs_duration_ms ?? m.qrs_width_ms ?? 'N/A'} ms`}
                          size="small"
                          variant="outlined"
                          sx={{ fontWeight: 700 }}
                        />
                        <Chip
                          icon={<AccessTimeIcon sx={{ fontSize: 15, color: '#6A1B9A' }} />}
                          label={`PR: ${m.pr_interval_ms ?? 'N/A'} ms`}
                          size="small"
                          variant="outlined"
                          sx={{ fontWeight: 700 }}
                        />
                        <Chip
                          icon={<SpeedIcon sx={{ fontSize: 15, color: '#2E7D32' }} />}
                          label={`CV_RR: ${m.cv_rr ?? 'N/A'}`}
                          size="small"
                          variant="outlined"
                          sx={{ fontWeight: 700 }}
                        />
                        {sqiVal !== null && (
                          <Chip
                            label={`Lead SQI: ${sqiVal.toFixed(2)}`}
                            size="small"
                            color={sqiVal >= 0.65 ? 'success' : 'warning'}
                            sx={{ fontWeight: 700 }}
                          />
                        )}
                      </Stack>

                      {/* Top-3 ML Differential Consensus */}
                      {differentials.length > 0 && (
                        <Box sx={{ bgcolor: '#F8FAFC', p: 1.5, borderRadius: 2, border: '1px solid #E2E8F0' }}>
                          <Typography variant="caption" sx={{ fontWeight: 800, color: '#334155', display: 'block', mb: 0.8 }}>
                            TOP-3 ML DIFFERENTIAL CONSENSUS
                          </Typography>
                          <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
                            {differentials.map((d, dIdx) => (
                              <Chip
                                key={`${d.diagnosis}-${dIdx}`}
                                label={`#${dIdx + 1} ${d.diagnosis} (${d.probability}%)`}
                                size="small"
                                sx={{
                                  bgcolor: dIdx === 0 ? '#E8F5E9' : '#FFFFFF',
                                  border: dIdx === 0 ? '1px solid #2E7D32' : '1px solid #CBD5E1',
                                  fontWeight: dIdx === 0 ? 800 : 600,
                                  color: '#0F172A',
                                }}
                              />
                            ))}
                          </Stack>
                        </Box>
                      )}

                      {/* Embedded Annotated Preview Image + Actions */}
                      {previewUri && (
                        <Box sx={{ mt: 'auto' }}>
                          <Box
                            sx={{
                              borderRadius: 2,
                              overflow: 'hidden',
                              border: '1px solid #CBD5E1',
                              bgcolor: '#FFFFFF',
                              mb: 1.5,
                            }}
                          >
                            <img
                              src={previewUri}
                              alt={`Annotated ${item.filename}`}
                              style={{ width: '100%', height: 'auto', display: 'block' }}
                            />
                          </Box>
                          <Stack direction="row" spacing={1.5} justifyContent="flex-end">
                            <Button
                              size="small"
                              variant="outlined"
                              startIcon={<FullscreenIcon />}
                              onClick={() => setZoomItem({ filename: item.filename, uri: previewUri, diagnosis: analysis.primary_diagnosis })}
                              sx={{ textTransform: 'none', fontWeight: 700 }}
                            >
                              Zoom Full-Screen
                            </Button>
                            <Button
                              size="small"
                              variant="contained"
                              startIcon={<DownloadIcon />}
                              onClick={() => handleDownloadPreview(item.filename, analysis)}
                              sx={{ bgcolor: '#008000', textTransform: 'none', fontWeight: 700, '&:hover': { bgcolor: '#006600' } }}
                            >
                              Download PNG
                            </Button>
                          </Stack>
                        </Box>
                      )}
                    </CardContent>
                  </Card>
                </Grid>
              );
            })}
          </Grid>
        )}

        {/* Full-Screen Zoom Modal */}
        <Dialog
          open={Boolean(zoomItem)}
          onClose={() => setZoomItem(null)}
          maxWidth="xl"
          fullWidth
        >
          <DialogTitle sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontWeight: 800 }}>
            <span>
              {zoomItem?.filename} — {zoomItem?.diagnosis}
            </span>
            <IconButton onClick={() => setZoomItem(null)}>
              <CloseIcon />
            </IconButton>
          </DialogTitle>
          <DialogContent dividers sx={{ bgcolor: '#F8FAFC', textAlign: 'center' }}>
            {zoomItem?.uri && (
              <img
                src={zoomItem.uri}
                alt={zoomItem.filename}
                style={{ width: '100%', maxWidth: '100%', height: 'auto', borderRadius: 8 }}
              />
            )}
          </DialogContent>
          <DialogActions>
            <Button onClick={() => setZoomItem(null)} variant="contained" sx={{ bgcolor: '#008000', fontWeight: 700 }}>
              Close
            </Button>
          </DialogActions>
        </Dialog>
      </Container>
    </Box>
  );
}
