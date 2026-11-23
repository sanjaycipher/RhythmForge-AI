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
  Tooltip,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TablePagination,
  Collapse,
} from '@mui/material';
import MonitorHeartIcon from '@mui/icons-material/MonitorHeart';
import CloudUploadIcon from '@mui/icons-material/CloudUpload';
import CheckCircleIcon from '@mui/icons-material/CheckCircle';
import WarningAmberIcon from '@mui/icons-material/WarningAmber';
import CloseIcon from '@mui/icons-material/Close';
import ReplayIcon from '@mui/icons-material/Replay';
import ImageIcon from '@mui/icons-material/Image';
import FavoriteIcon from '@mui/icons-material/Favorite';
import TimelineIcon from '@mui/icons-material/Timeline';
import SpeedIcon from '@mui/icons-material/Speed';
import AccessTimeIcon from '@mui/icons-material/AccessTime';
import PlayArrowIcon from '@mui/icons-material/PlayArrow';
import DownloadIcon from '@mui/icons-material/Download';
import ZoomInIcon from '@mui/icons-material/ZoomIn';
import FullscreenIcon from '@mui/icons-material/Fullscreen';
import TableChartIcon from '@mui/icons-material/TableChart';
import KeyboardArrowDownIcon from '@mui/icons-material/KeyboardArrowDown';
import KeyboardArrowUpIcon from '@mui/icons-material/KeyboardArrowUp';
import LayersIcon from '@mui/icons-material/Layers';
import { analyzeImage, analyzeECG, generateRhythm } from './api/client';

export default function App() {
  const [file, setFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [generatingType, setGeneratingType] = useState(null);
  const [error, setError] = useState(null);
  const [results, setResults] = useState(null);

  // Stage 4 UI States: Full-Screen Zoom modal & Beat-by-Beat Table
  const [zoomOpen, setZoomOpen] = useState(false);
  const [zoomScale, setZoomScale] = useState(100); // 100%, 150%, 200%
  const [showBeatTable, setShowBeatTable] = useState(false);
  const [page, setPage] = useState(0);
  const [rowsPerPage, setRowsPerPage] = useState(10);

  const fileInputRef = useRef(null);

  const testRhythms = [
    {
      id: 'normal',
      label: 'Normal Sinus',
      sublabel: 'Regular NSR (75 bpm, intact P)',
      color: '#008000',
      bgHover: '#E8F5E9',
    },
    {
      id: 'afib',
      label: 'Atrial Fibrillation',
      sublabel: 'Irregularly irregular, absent P',
      color: '#D32F2F',
      bgHover: '#FFEBEE',
    },
    {
      id: 'svt',
      label: 'SVT',
      sublabel: 'Narrow complex tach (>150 bpm)',
      color: '#C2185B',
      bgHover: '#FCE4EC',
    },
    {
      id: 'vtach',
      label: 'VTach',
      sublabel: 'Wide complex monomorphic (>140ms)',
      color: '#B71C1C',
      bgHover: '#FFEBEE',
    },
  ];

  const processSelectedFile = (selectedFile) => {
    const validExtensions = /\.(png|jpe?g)$/i;
    if (!validExtensions.test(selectedFile.name)) {
      setError('Please upload an ECG rhythm strip image in PNG or JPG format.');
      return;
    }

    setFile(selectedFile);
    setError(null);
    setResults(null);

    const previewUrl = URL.createObjectURL(selectedFile);
    setImagePreview(previewUrl);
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
      processSelectedFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      processSelectedFile(e.target.files[0]);
    }
  };

  const handleRemoveFile = (e) => {
    e.stopPropagation();
    setFile(null);
    if (imagePreview) {
      URL.revokeObjectURL(imagePreview);
      setImagePreview(null);
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    setResults(null);
    setError(null);
  };

  const handleAnalyze = async () => {
    if (!file) return;

    setLoading(true);
    setError(null);

    try {
      const fileNameLower = file.name.toLowerCase();
      let data;
      if (fileNameLower.endsWith('.csv') || fileNameLower.endsWith('.txt')) {
        data = await analyzeECG(file, 500);
      } else {
        // Direct Deep Learning U-Net Digitizer endpoint (/api/analyze-image)
        data = await analyzeImage(file);
      }
      setResults(data);
    } catch (err) {
      const message =
        err.response?.data?.detail ||
        err.message ||
        'Failed to analyze rhythm strip. Ensure the image has clear contrast and the backend is running.';
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  const handleGenerateRhythm = async (rhythmId) => {
    setGeneratingType(rhythmId);
    setError(null);
    // Clear file selection
    setFile(null);
    if (imagePreview) {
      URL.revokeObjectURL(imagePreview);
      setImagePreview(null);
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }

    try {
      const data = await generateRhythm(rhythmId);
      setResults(data);
    } catch (err) {
      const message =
        err.response?.data?.detail ||
        err.message ||
        'Failed to generate synthetic rhythm.';
      setError(message);
    } finally {
      setGeneratingType(null);
    }
  };

  const handleReset = () => {
    setFile(null);
    if (imagePreview) {
      URL.revokeObjectURL(imagePreview);
      setImagePreview(null);
    }
    setResults(null);
    setError(null);
    setZoomOpen(false);
    setShowBeatTable(false);
    setPage(0);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const getDiagnosisColor = (severity) => {
    switch (severity) {
      case 'critical':
      case 'abnormal':
        return '#D32F2F'; // Red
      case 'warning':
        return '#ED6C02'; // Amber
      case 'normal':
      default:
        return '#008000'; // Medical Green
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

  // Helper to get beat badge styling
  const getBeatBadgeStyle = (beatType) => {
    switch (beatType) {
      case 'N':
        return { label: 'Normal (N)', color: '#2E7D32', bg: '#E8F5E9', border: '#A5D6A7' };
      case 'PVC':
        return { label: 'Ventricular (PVC)', color: '#D32F2F', bg: '#FFEBEE', border: '#EF9A9A' };
      case 'PAC':
        return { label: 'Atrial (PAC)', color: '#ED6C02', bg: '#FFF3E0', border: '#FFCC80' };
      case 'Escape':
        return { label: 'Escape', color: '#7B1FA2', bg: '#F3E5F5', border: '#CE93D8' };
      case 'Artifact':
        return { label: 'Artifact', color: '#616161', bg: '#EEEEEE', border: '#BDBDBD' };
      default:
        return { label: beatType || 'Unknown', color: '#333333', bg: '#F5F5F5', border: '#E0E0E0' };
    }
  };

  // Extract SQI from debug_info or compute from metrics
  const getSQIValue = () => {
    if (!results) return null;
    const info = results.debug_info?.lead_isolation_info;
    if (info) {
      const match = info.match(/SQI\s*=\s*([0-9.]+)/i);
      if (match) {
        return parseFloat(match[1]);
      }
    }
    return null;
  };

  // Build clean image data URI
  const previewDataUri = results?.annotated_preview_base64
    ? results.annotated_preview_base64.startsWith('data:image')
      ? results.annotated_preview_base64
      : `data:image/png;base64,${results.annotated_preview_base64}`
    : null;

  // Handle PNG Download
  const handleDownloadPreview = () => {
    if (!previewDataUri) return;
    const safeDiag = (results.primary_diagnosis || 'Findings').replace(/[^a-zA-Z0-9_-]/g, '_');
    const link = document.createElement('a');
    link.href = previewDataUri;
    link.download = `ECG_AI_Annotated_${safeDiag}.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const isBusy = loading || generatingType !== null;

  // Compute beat stats
  const beatList = results?.beat_annotations || [];
  const normalCount = beatList.filter((b) => b.beat_type === 'N').length;
  const pvcCount =
    beatList.filter((b) => b.beat_type === 'PVC').length || results?.debug_info?.num_pvc_beats || 0;
  const pacCount =
    beatList.filter((b) => b.beat_type === 'PAC').length || results?.debug_info?.num_pac_beats || 0;
  const escapeCount = beatList.filter((b) => b.beat_type === 'Escape').length;
  const artifactWindowCount =
    results?.artifact_windows?.length ?? results?.debug_info?.artifact_windows_count ?? 0;
  const sqiValue = getSQIValue();

  return (
    <Box
      sx={{
        minHeight: '100vh',
        bgcolor: '#FFFFFF',
        color: '#000000',
        py: { xs: 4, md: 6 },
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      <Container maxWidth="lg" sx={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
        {/* Top Header Section */}
        <Box sx={{ textAlign: 'center', mb: 4 }}>
          <Stack
            direction="row"
            spacing={1.5}
            justifyContent="center"
            alignItems="center"
            sx={{ mb: 1 }}
          >
            <MonitorHeartIcon sx={{ fontSize: 46, color: '#008000' }} />
            <Typography
              variant="h3"
              component="h1"
              sx={{ color: '#008000', fontWeight: 800, letterSpacing: '-0.5px' }}
            >
              Rhythm Strip Analyzer
            </Typography>
          </Stack>
          <Typography variant="subtitle1" sx={{ color: '#555555', fontWeight: 500 }}>
            Precision 1-Lead & 3-Lead Cardiac Rhythm Classification & Simulation Engine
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

        {/* SECTION 1: Test Rhythm Generator */}
        <Paper
          elevation={0}
          sx={{
            p: 3,
            mb: 3,
            borderRadius: 3,
            border: '1.5px solid #E0E0E0',
            bgcolor: '#FAFAFA',
          }}
        >
          <Stack direction="row" alignItems="center" spacing={1} sx={{ mb: 0.5 }}>
            <PlayArrowIcon sx={{ color: '#008000', fontSize: 22 }} />
            <Typography variant="h6" sx={{ fontWeight: 800, color: '#000000' }}>
              Or Generate a Test Rhythm
            </Typography>
          </Stack>
          <Typography variant="body2" sx={{ color: '#666666', mb: 2.5 }}>
            Instantly simulate a 10-second high-resolution ECG at 500Hz and pass it through the clinical classification rules:
          </Typography>

          <Grid container spacing={2}>
            {testRhythms.map((rhythm) => {
              const isThisGenerating = generatingType === rhythm.id;
              return (
                <Grid item xs={6} sm={3} key={rhythm.id}>
                  <Button
                    fullWidth
                    variant="outlined"
                    disabled={isBusy}
                    onClick={() => handleGenerateRhythm(rhythm.id)}
                    sx={{
                      py: 1.6,
                      px: 1.5,
                      height: '100%',
                      display: 'flex',
                      flexDirection: 'column',
                      alignItems: 'center',
                      justifyContent: 'center',
                      textTransform: 'none',
                      borderColor: rhythm.color,
                      color: rhythm.color,
                      bgcolor: '#FFFFFF',
                      borderRadius: 2,
                      borderWidth: '1.5px',
                      transition: 'all 0.2s ease-in-out',
                      '&:hover': {
                        borderWidth: '1.5px',
                        borderColor: rhythm.color,
                        bgcolor: rhythm.bgHover,
                        transform: 'translateY(-2px)',
                        boxShadow: `0 4px 10px rgba(0,0,0,0.08)`,
                      },
                      '&:disabled': {
                        borderColor: '#CCCCCC',
                        color: '#999999',
                        bgcolor: '#F5F5F5',
                      },
                    }}
                  >
                    {isThisGenerating ? (
                      <CircularProgress size={22} sx={{ color: rhythm.color, my: 0.5 }} />
                    ) : (
                      <>
                        <Typography
                          variant="subtitle2"
                          sx={{ fontWeight: 800, textAlign: 'center', lineHeight: 1.2 }}
                        >
                          {rhythm.label}
                        </Typography>
                        <Typography
                          variant="caption"
                          sx={{
                            color: '#666666',
                            textAlign: 'center',
                            fontSize: '0.72rem',
                            mt: 0.5,
                            lineHeight: 1.15,
                          }}
                        >
                          {rhythm.sublabel}
                        </Typography>
                      </>
                    )}
                  </Button>
                </Grid>
              );
            })}
          </Grid>
        </Paper>

        {/* Divider with Label */}
        <Divider sx={{ my: 2, color: '#888888', fontSize: '0.82rem', fontWeight: 700, letterSpacing: 1 }}>
          OR UPLOAD RHYTHM STRIP IMAGE
        </Divider>

        {/* SECTION 2: Image Upload Box */}
        <Paper
          elevation={0}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => !isBusy && fileInputRef.current?.click()}
          sx={{
            p: { xs: 3, md: 4 },
            mt: 2,
            mb: 3,
            border: '2px dashed',
            borderColor: isDragging ? '#008000' : file ? '#008000' : '#CCCCCC',
            borderRadius: 3,
            bgcolor: isDragging ? '#F1F8F1' : file ? '#F9FBF9' : '#FFFFFF',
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
            ref={fileInputRef}
            onChange={handleFileChange}
            accept="image/png, image/jpeg, image/jpg"
            style={{ display: 'none' }}
          />

          {!file ? (
            <Box>
              <CloudUploadIcon sx={{ fontSize: 50, color: '#008000', mb: 1 }} />
              <Typography variant="h6" sx={{ fontWeight: 700, color: '#000000', mb: 0.5 }}>
                Click or Drag & Drop ECG Rhythm Strip Image
              </Typography>
              <Typography variant="body2" sx={{ color: '#666666' }}>
                Accepts 1-lead or 3-lead rhythm strips (PNG, JPG). Top & bottom annotations automatically filtered.
              </Typography>
            </Box>
          ) : (
            <Stack spacing={2} alignItems="center">
              {imagePreview && (
                <Box
                  sx={{
                    width: '100%',
                    maxHeight: 180,
                    overflow: 'hidden',
                    borderRadius: 2,
                    border: '1px solid #008000',
                    bgcolor: '#FFFFFF',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    p: 1,
                  }}
                >
                  <img
                    src={imagePreview}
                    alt="Rhythm Strip Preview"
                    style={{
                      maxWidth: '100%',
                      maxHeight: 160,
                      objectFit: 'contain',
                    }}
                  />
                </Box>
              )}

              <Stack
                direction="row"
                spacing={1.5}
                alignItems="center"
                sx={{
                  bgcolor: '#FFFFFF',
                  px: 2.5,
                  py: 1,
                  borderRadius: 2,
                  border: '1px solid #008000',
                }}
              >
                <ImageIcon sx={{ color: '#008000' }} />
                <Typography sx={{ fontWeight: 600, color: '#000000' }}>{file.name}</Typography>
                <Typography variant="caption" sx={{ color: '#777777' }}>
                  ({(file.size / 1024).toFixed(1)} KB)
                </Typography>
                <Button
                  size="small"
                  onClick={handleRemoveFile}
                  sx={{ minWidth: 'auto', p: 0.5, color: '#777777', '&:hover': { color: '#D32F2F' } }}
                >
                  <CloseIcon fontSize="small" />
                </Button>
              </Stack>
            </Stack>
          )}
        </Paper>

        {/* Action Button: Analyze Rhythm */}
        <Box sx={{ textAlign: 'center', mb: 4 }}>
          <Button
            variant="contained"
            disabled={!file || isBusy}
            onClick={handleAnalyze}
            sx={{
              bgcolor: '#008000',
              color: '#FFFFFF',
              fontWeight: 800,
              fontSize: '1.1rem',
              py: 1.5,
              px: 6,
              borderRadius: 2,
              textTransform: 'none',
              boxShadow: '0 4px 14px rgba(0, 128, 0, 0.35)',
              '&:hover': {
                bgcolor: '#006600',
              },
              '&:disabled': {
                bgcolor: '#E0E0E0',
                color: '#9E9E9E',
              },
            }}
          >
            {loading ? (
              <Stack direction="row" spacing={1.5} alignItems="center">
                <CircularProgress size={24} sx={{ color: '#FFFFFF' }} />
                <span>Extracting Rhythm & Classifying...</span>
              </Stack>
            ) : (
              'Analyze Uploaded Strip'
            )}
          </Button>
        </Box>

        {/* SECTION 3: Results Display */}
        {results && !isBusy && (
          <Card
            sx={{
              borderRadius: 3,
              border: '2px solid #008000',
              bgcolor: '#FFFFFF',
              mb: 4,
              overflow: 'hidden',
              boxShadow: '0 6px 20px rgba(0,0,0,0.06)',
            }}
          >
            {/* Top Severity Bar */}
            {(() => {
              const badge = getSeverityBadge(results.severity);
              return (
                <Box
                  sx={{
                    bgcolor: badge.bg,
                    borderBottom: `1px solid ${badge.color}`,
                    px: 3,
                    py: 1.2,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                  }}
                >
                  <Chip
                    label={badge.label}
                    size="small"
                    sx={{
                      bgcolor: badge.color,
                      color: '#FFFFFF',
                      fontWeight: 800,
                      fontSize: '0.75rem',
                      letterSpacing: 0.5,
                    }}
                  />
                  <Button
                    size="small"
                    startIcon={<ReplayIcon />}
                    onClick={handleReset}
                    sx={{ color: '#008000', fontWeight: 600, textTransform: 'none' }}
                  >
                    Reset & Start Over
                  </Button>
                </Box>
              );
            })()}

            <CardContent sx={{ p: { xs: 2.5, md: 4 } }}>
              {/* Primary Diagnosis in Massive Typography & Prominent Confidence Level */}
              <Box sx={{ textAlign: 'center', mb: 3 }}>
                <Typography variant="overline" sx={{ color: '#777777', fontWeight: 700, letterSpacing: 1.5 }}>
                  PRIMARY CLINICAL DIAGNOSIS
                </Typography>

                <Typography
                  variant="h1"
                  component="div"
                  sx={{
                    fontWeight: 900,
                    color: getDiagnosisColor(results.severity),
                    fontSize: { xs: '2.4rem', sm: '3.4rem', md: '4rem' },
                    lineHeight: 1.1,
                    textTransform: 'uppercase',
                    letterSpacing: '-0.5px',
                    mt: 1,
                    mb: 2,
                    wordBreak: 'break-word',
                  }}
                >
                  {results.primary_diagnosis}
                </Typography>

                {/* Clear Confidence Level Badge */}
                <Box
                  sx={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 1,
                    bgcolor: '#E8F5E9',
                    border: '1.5px solid #008000',
                    borderRadius: 3,
                    px: 2.5,
                    py: 0.8,
                    mb: 2,
                  }}
                >
                  <CheckCircleIcon sx={{ color: '#008000', fontSize: 22 }} />
                  <Typography
                    sx={{
                      fontWeight: 800,
                      color: '#008000',
                      fontSize: '1.1rem',
                      letterSpacing: 0.5,
                    }}
                  >
                    Confidence: {results.confidence_percent || 95}%
                  </Typography>
                </Box>

                <Typography
                  variant="body1"
                  sx={{ color: '#444444', maxWidth: 700, mx: 'auto', fontSize: '1.05rem', lineHeight: 1.5 }}
                >
                  {results.description}
                </Typography>
              </Box>

              <Divider sx={{ my: 3, borderColor: '#E0E0E0' }} />

              {/* Supporting Metrics Cards */}
              <Typography
                variant="subtitle2"
                sx={{ color: '#008000', fontWeight: 700, mb: 2, textTransform: 'uppercase', letterSpacing: 0.5 }}
              >
                Supporting Metrics
              </Typography>

              <Grid container spacing={2} sx={{ mb: 3 }}>
                {/* Heart Rate */}
                <Grid item xs={6} sm={4}>
                  <Box
                    sx={{
                      p: 2,
                      bgcolor: '#F9FBF9',
                      borderRadius: 2,
                      border: '1px solid #D7E8D7',
                      textAlign: 'center',
                    }}
                  >
                    <Stack direction="row" spacing={0.5} justifyContent="center" alignItems="center" sx={{ mb: 0.5 }}>
                      <FavoriteIcon sx={{ color: '#008000', fontSize: 18 }} />
                      <Typography variant="caption" sx={{ color: '#666666', fontWeight: 700 }}>
                        HEART RATE
                      </Typography>
                    </Stack>
                    <Typography variant="h5" sx={{ fontWeight: 800, color: '#000000' }}>
                      {results.metrics.heart_rate_bpm}
                    </Typography>
                    <Typography variant="caption" sx={{ color: '#777777' }}>
                      bpm
                    </Typography>
                  </Box>
                </Grid>

                {/* RR Std Dev */}
                <Grid item xs={6} sm={4}>
                  <Box
                    sx={{
                      p: 2,
                      bgcolor: '#F9FBF9',
                      borderRadius: 2,
                      border: '1px solid #D7E8D7',
                      textAlign: 'center',
                    }}
                  >
                    <Stack direction="row" spacing={0.5} justifyContent="center" alignItems="center" sx={{ mb: 0.5 }}>
                      <TimelineIcon sx={{ color: '#008000', fontSize: 18 }} />
                      <Typography variant="caption" sx={{ color: '#666666', fontWeight: 700 }}>
                        RR VARIANCE
                      </Typography>
                    </Stack>
                    <Typography variant="h5" sx={{ fontWeight: 800, color: '#000000' }}>
                      {results.metrics.rr_std_dev}
                    </Typography>
                    <Typography variant="caption" sx={{ color: '#777777' }}>
                      seconds
                    </Typography>
                  </Box>
                </Grid>

                {/* QRS Width */}
                <Grid item xs={6} sm={4}>
                  <Box
                    sx={{
                      p: 2,
                      bgcolor: '#F9FBF9',
                      borderRadius: 2,
                      border: '1px solid #D7E8D7',
                      textAlign: 'center',
                    }}
                  >
                    <Stack direction="row" spacing={0.5} justifyContent="center" alignItems="center" sx={{ mb: 0.5 }}>
                      <SpeedIcon sx={{ color: '#008000', fontSize: 18 }} />
                      <Typography variant="caption" sx={{ color: '#666666', fontWeight: 700 }}>
                        QRS WIDTH
                      </Typography>
                    </Stack>
                    <Typography variant="h5" sx={{ fontWeight: 800, color: '#000000' }}>
                      {results.metrics.qrs_width_ms}
                    </Typography>
                    <Typography variant="caption" sx={{ color: '#777777' }}>
                      ms
                    </Typography>
                  </Box>
                </Grid>

                {/* PR Interval */}
                <Grid item xs={6} sm={6}>
                  <Box
                    sx={{
                      p: 2,
                      bgcolor: '#F9FBF9',
                      borderRadius: 2,
                      border: '1px solid #D7E8D7',
                      textAlign: 'center',
                    }}
                  >
                    <Stack direction="row" spacing={0.5} justifyContent="center" alignItems="center" sx={{ mb: 0.5 }}>
                      <AccessTimeIcon sx={{ color: '#008000', fontSize: 18 }} />
                      <Typography variant="caption" sx={{ color: '#666666', fontWeight: 700 }}>
                        PR INTERVAL
                      </Typography>
                    </Stack>
                    <Typography variant="h5" sx={{ fontWeight: 800, color: '#000000' }}>
                      {results.metrics.pr_interval_ms}
                    </Typography>
                    <Typography variant="caption" sx={{ color: '#777777' }}>
                      ms
                    </Typography>
                  </Box>
                </Grid>

                {/* P-Wave Presence */}
                <Grid item xs={12} sm={6}>
                  <Box
                    sx={{
                      p: 2,
                      bgcolor: '#F9FBF9',
                      borderRadius: 2,
                      border: '1px solid #D7E8D7',
                      textAlign: 'center',
                    }}
                  >
                    <Stack direction="row" spacing={0.5} justifyContent="center" alignItems="center" sx={{ mb: 0.5 }}>
                      <MonitorHeartIcon sx={{ color: '#008000', fontSize: 18 }} />
                      <Typography variant="caption" sx={{ color: '#666666', fontWeight: 700 }}>
                        P-WAVE PRESENCE
                      </Typography>
                    </Stack>
                    <Typography variant="h5" sx={{ fontWeight: 800, color: '#000000' }}>
                      {Math.round(results.metrics.p_wave_presence * 100)}%
                    </Typography>
                    <Typography variant="caption" sx={{ color: '#777777' }}>
                      ({results.metrics.num_p_peaks} P-peaks / {results.metrics.num_r_peaks} R-peaks)
                    </Typography>
                  </Box>
                </Grid>
              </Grid>

              {/* ========================================================================= */}
              {/* STAGE 4: Dedicated "AI Vision & Beat-by-Beat Annotated Findings" Card     */}
              {/* ========================================================================= */}
              {previewDataUri && (
                <Card
                  elevation={0}
                  sx={{
                    mb: 3,
                    borderRadius: 3,
                    border: '2px solid #008000',
                    bgcolor: '#FFFFFF',
                    overflow: 'hidden',
                  }}
                >
                  {/* Card Header with Title & Action Buttons */}
                  <Box
                    sx={{
                      p: 2.5,
                      bgcolor: '#F1F8F1',
                      borderBottom: '1.5px solid #C8E6C9',
                      display: 'flex',
                      flexDirection: { xs: 'column', sm: 'row' },
                      alignItems: { xs: 'flex-start', sm: 'center' },
                      justifyContent: 'space-between',
                      gap: 2,
                    }}
                  >
                    <Box>
                      <Stack direction="row" spacing={1} alignItems="center">
                        <TimelineIcon sx={{ color: '#008000', fontSize: 26 }} />
                        <Typography variant="h6" sx={{ fontWeight: 800, color: '#008000' }}>
                          AI Vision & Beat-by-Beat Annotated Findings
                        </Typography>
                      </Stack>
                      <Typography variant="caption" sx={{ color: '#555555', display: 'block', mt: 0.3 }}>
                        High-DPI 2-Panel View: Lead SQI Segmentation & 25 mm/s Medical Grid Waveform Delineation
                      </Typography>
                    </Box>

                    {/* Two Clean Action Buttons */}
                    <Stack direction="row" spacing={1.5} sx={{ width: { xs: '100%', sm: 'auto' } }}>
                      <Button
                        variant="outlined"
                        size="small"
                        startIcon={<DownloadIcon />}
                        onClick={handleDownloadPreview}
                        sx={{
                          borderColor: '#008000',
                          color: '#008000',
                          fontWeight: 700,
                          textTransform: 'none',
                          borderRadius: 2,
                          px: 2,
                          py: 0.8,
                          '&:hover': {
                            borderColor: '#006600',
                            bgcolor: '#E8F5E9',
                          },
                        }}
                      >
                        Download Annotated PNG
                      </Button>
                      <Button
                        variant="contained"
                        size="small"
                        startIcon={<ZoomInIcon />}
                        onClick={() => {
                          setZoomScale(100);
                          setZoomOpen(true);
                        }}
                        sx={{
                          bgcolor: '#008000',
                          color: '#FFFFFF',
                          fontWeight: 700,
                          textTransform: 'none',
                          borderRadius: 2,
                          px: 2,
                          py: 0.8,
                          boxShadow: 'none',
                          '&:hover': {
                            bgcolor: '#006600',
                            boxShadow: '0 2px 8px rgba(0, 128, 0, 0.3)',
                          },
                        }}
                      >
                        Full-Screen Zoom
                      </Button>
                    </Stack>
                  </Box>

                  {/* Summary Chips Row */}
                  <Box
                    sx={{
                      px: 2.5,
                      py: 1.5,
                      bgcolor: '#FAFAFA',
                      borderBottom: '1px solid #EAEAEA',
                    }}
                  >
                    <Stack
                      direction="row"
                      spacing={1}
                      flexWrap="wrap"
                      useFlexGap
                      alignItems="center"
                    >
                      <Chip
                        icon={<FavoriteIcon sx={{ fontSize: '16px !important' }} />}
                        label={`Total Beats: ${beatList.length || results.metrics.num_r_peaks}`}
                        size="small"
                        sx={{ bgcolor: '#E8F5E9', color: '#1B5E20', fontWeight: 700 }}
                      />
                      {normalCount > 0 && (
                        <Chip
                          label={`Normal (N): ${normalCount}`}
                          size="small"
                          sx={{ bgcolor: '#E8F5E9', color: '#2E7D32', fontWeight: 600 }}
                        />
                      )}
                      {pvcCount > 0 && (
                        <Chip
                          label={`PVC: ${pvcCount}`}
                          size="small"
                          sx={{ bgcolor: '#FFEBEE', color: '#C62828', fontWeight: 700 }}
                        />
                      )}
                      {pacCount > 0 && (
                        <Chip
                          label={`PAC: ${pacCount}`}
                          size="small"
                          sx={{ bgcolor: '#FFF3E0', color: '#E65100', fontWeight: 700 }}
                        />
                      )}
                      {escapeCount > 0 && (
                        <Chip
                          label={`Escape: ${escapeCount}`}
                          size="small"
                          sx={{ bgcolor: '#F3E5F5', color: '#6A1B9A', fontWeight: 700 }}
                        />
                      )}
                      <Chip
                        label={
                          artifactWindowCount > 0
                            ? `Ignored Artifact Windows: ${artifactWindowCount}`
                            : 'Artifact Windows: 0 (Clean Signal)'
                        }
                        size="small"
                        sx={{
                          bgcolor: artifactWindowCount > 0 ? '#FFF3E0' : '#F5F5F5',
                          color: artifactWindowCount > 0 ? '#E65100' : '#616161',
                          fontWeight: 600,
                        }}
                      />
                      {sqiValue !== null && (
                        <Chip
                          icon={<LayersIcon sx={{ fontSize: '15px !important' }} />}
                          label={`Lead SQI: ${(sqiValue * 100).toFixed(0)}% (${
                            sqiValue >= 0.75 ? 'High Quality' : sqiValue >= 0.5 ? 'Moderate' : 'Low SQI'
                          })`}
                          size="small"
                          sx={{
                            bgcolor: sqiValue >= 0.75 ? '#E8F5E9' : '#FFF3E0',
                            color: sqiValue >= 0.75 ? '#2E7D32' : '#E65100',
                            fontWeight: 700,
                          }}
                        />
                      )}
                      <Chip
                        label={`Primary: ${results.primary_diagnosis}`}
                        size="small"
                        sx={{
                          bgcolor: results.severity === 'critical' || results.severity === 'abnormal' ? '#FFEBEE' : '#E8F5E9',
                          color: results.severity === 'critical' || results.severity === 'abnormal' ? '#C62828' : '#2E7D32',
                          fontWeight: 700,
                        }}
                      />
                    </Stack>
                  </Box>

                  {/* Findings Image Preview Container with Click-to-Zoom */}
                  <Box
                    onClick={() => {
                      setZoomScale(100);
                      setZoomOpen(true);
                    }}
                    sx={{
                      p: 1.5,
                      textAlign: 'center',
                      bgcolor: '#FFFFFF',
                      cursor: 'pointer',
                      position: 'relative',
                      overflow: 'hidden',
                      '&:hover .zoom-overlay': {
                        opacity: 1,
                      },
                    }}
                  >
                    <Box
                      component="img"
                      src={previewDataUri}
                      alt="AI Annotated ECG Findings Preview"
                      sx={{
                        width: '100%',
                        maxHeight: { xs: 400, sm: 550, md: 680 },
                        objectFit: 'contain',
                        borderRadius: 2,
                        display: 'block',
                        mx: 'auto',
                        border: '1px solid #E0E0E0',
                        boxShadow: 'inset 0 0 8px rgba(0,0,0,0.03)',
                      }}
                    />

                    {/* Subtle Hover Hint */}
                    <Box
                      className="zoom-overlay"
                      sx={{
                        position: 'absolute',
                        bottom: 24,
                        right: 28,
                        bgcolor: 'rgba(0, 0, 0, 0.75)',
                        color: '#FFFFFF',
                        px: 2,
                        py: 0.8,
                        borderRadius: 2,
                        display: 'flex',
                        alignItems: 'center',
                        gap: 1,
                        opacity: 0,
                        transition: 'opacity 0.2s ease-in-out',
                        pointerEvents: 'none',
                      }}
                    >
                      <ZoomInIcon fontSize="small" />
                      <Typography variant="caption" sx={{ fontWeight: 600 }}>
                        Click to inspect at 100% full-screen zoom
                      </Typography>
                    </Box>
                  </Box>

                  {/* Collapsible Beat-by-Beat Delineation Table */}
                  {beatList.length > 0 && (
                    <Box sx={{ borderTop: '1px solid #EAEAEA' }}>
                      <Box
                        onClick={() => setShowBeatTable(!showBeatTable)}
                        sx={{
                          p: 1.8,
                          px: 2.5,
                          bgcolor: '#FAFAFA',
                          cursor: 'pointer',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          '&:hover': { bgcolor: '#F0F4F0' },
                        }}
                      >
                        <Stack direction="row" spacing={1} alignItems="center">
                          <TableChartIcon sx={{ color: '#008000', fontSize: 20 }} />
                          <Typography variant="subtitle2" sx={{ fontWeight: 700, color: '#008000' }}>
                            Beat-by-Beat Annotation Ledger ({beatList.length} Complexes Detected)
                          </Typography>
                        </Stack>
                        <Stack direction="row" spacing={0.5} alignItems="center">
                          <Typography variant="caption" sx={{ color: '#666666', fontWeight: 600 }}>
                            {showBeatTable ? 'Hide Table' : 'Show Details'}
                          </Typography>
                          {showBeatTable ? (
                            <KeyboardArrowUpIcon sx={{ color: '#008000' }} />
                          ) : (
                            <KeyboardArrowDownIcon sx={{ color: '#008000' }} />
                          )}
                        </Stack>
                      </Box>

                      <Collapse in={showBeatTable}>
                        <TableContainer sx={{ maxHeight: 380 }}>
                          <Table size="small" stickyHeader>
                            <TableHead>
                              <TableRow>
                                <TableCell sx={{ fontWeight: 700, bgcolor: '#F1F8F1' }}>#</TableCell>
                                <TableCell sx={{ fontWeight: 700, bgcolor: '#F1F8F1' }}>Time (s)</TableCell>
                                <TableCell sx={{ fontWeight: 700, bgcolor: '#F1F8F1' }}>Sample Idx</TableCell>
                                <TableCell sx={{ fontWeight: 700, bgcolor: '#F1F8F1' }}>Instant BPM</TableCell>
                                <TableCell sx={{ fontWeight: 700, bgcolor: '#F1F8F1' }}>PR Interval</TableCell>
                                <TableCell sx={{ fontWeight: 700, bgcolor: '#F1F8F1' }}>QRS Width</TableCell>
                                <TableCell sx={{ fontWeight: 700, bgcolor: '#F1F8F1' }}>Classification</TableCell>
                              </TableRow>
                            </TableHead>
                            <TableBody>
                              {beatList
                                .slice(page * rowsPerPage, page * rowsPerPage + rowsPerPage)
                                .map((beat, index) => {
                                  const beatNum = page * rowsPerPage + index + 1;
                                  const style = getBeatBadgeStyle(beat.beat_type);
                                  return (
                                    <TableRow
                                      key={beatNum}
                                      hover
                                      sx={{ '&:nth-of-type(even)': { bgcolor: '#FCFCFC' } }}
                                    >
                                      <TableCell sx={{ fontWeight: 600 }}>{beatNum}</TableCell>
                                      <TableCell>{beat.time_sec.toFixed(2)}s</TableCell>
                                      <TableCell sx={{ color: '#666666', fontFamily: 'monospace' }}>
                                        {beat.sample_idx}
                                      </TableCell>
                                      <TableCell sx={{ fontWeight: 700 }}>
                                        {beat.instant_bpm.toFixed(1)}
                                      </TableCell>
                                      <TableCell>
                                        {beat.pr_ms ? `${Math.round(beat.pr_ms)} ms` : '—'}
                                      </TableCell>
                                      <TableCell>
                                        <Typography
                                          component="span"
                                          sx={{
                                            fontWeight: beat.qrs_ms >= 120 ? 800 : 500,
                                            color: beat.qrs_ms >= 120 ? '#D32F2F' : 'inherit',
                                          }}
                                        >
                                          {Math.round(beat.qrs_ms)} ms
                                        </Typography>
                                      </TableCell>
                                      <TableCell>
                                        <Chip
                                          label={style.label}
                                          size="small"
                                          sx={{
                                            bgcolor: style.bg,
                                            color: style.color,
                                            border: `1px solid ${style.border}`,
                                            fontWeight: 700,
                                            fontSize: '0.72rem',
                                            height: 22,
                                          }}
                                        />
                                      </TableCell>
                                    </TableRow>
                                  );
                                })}
                            </TableBody>
                          </Table>
                        </TableContainer>
                        <TablePagination
                          rowsPerPageOptions={[5, 10, 25, 50]}
                          component="div"
                          count={beatList.length}
                          rowsPerPage={rowsPerPage}
                          page={page}
                          onPageChange={(e, newPage) => setPage(newPage)}
                          onRowsPerPageChange={(e) => {
                            setRowsPerPage(parseInt(e.target.value, 10));
                            setPage(0);
                          }}
                          sx={{ borderTop: '1px solid #EAEAEA', bgcolor: '#FAFAFA' }}
                        />
                      </Collapse>
                    </Box>
                  )}
                </Card>
              )}

              {/* Rationale & Findings Checklist */}
              {results.supporting_findings && results.supporting_findings.length > 0 && (
                <Box sx={{ mt: 2 }}>
                  <Typography
                    variant="subtitle2"
                    sx={{ color: '#008000', fontWeight: 700, mb: 1.5, textTransform: 'uppercase', letterSpacing: 0.5 }}
                  >
                    Diagnostic Criteria Triggered
                  </Typography>
                  <Stack spacing={1}>
                    {results.supporting_findings.map((finding, idx) => (
                      <Box
                        key={idx}
                        sx={{
                          p: 1.5,
                          borderRadius: 2,
                          bgcolor: '#F9FBF9',
                          border: '1px solid #D7E8D7',
                          display: 'flex',
                          alignItems: 'center',
                          gap: 1.2,
                        }}
                      >
                        <CheckCircleIcon sx={{ color: '#008000', fontSize: 20 }} />
                        <Typography sx={{ color: '#000000', fontWeight: 600, fontSize: '0.95rem' }}>
                          {finding}
                        </Typography>
                      </Box>
                    ))}
                  </Stack>
                </Box>
              )}

              {/* U-Net & Signal Processing Debug Diagnostics */}
              {results.debug_info && (
                <Box sx={{ mt: 3, p: 2, bgcolor: '#F4F7F4', borderRadius: 2, border: '1px dashed #008000' }}>
                  <Typography
                    variant="subtitle2"
                    sx={{ color: '#008000', fontWeight: 700, mb: 1, textTransform: 'uppercase', letterSpacing: 0.5 }}
                  >
                    Deep Learning Digitizer & Raw Signal Debug
                  </Typography>
                  <Grid container spacing={1.5}>
                    <Grid item xs={12} sm={6}>
                      <Typography variant="body2" sx={{ color: '#555555' }}>
                        <strong>Image Resolution:</strong> {results.debug_info.image_dimensions || 'N/A'}
                      </Typography>
                    </Grid>
                    <Grid item xs={12} sm={6}>
                      <Typography variant="body2" sx={{ color: '#555555' }}>
                        <strong>U-Net Output Shape:</strong>{' '}
                        {results.debug_info.unet_signal_shape || results.debug_info.signal_shape || 'N/A'}
                      </Typography>
                    </Grid>
                    <Grid item xs={12} sm={6}>
                      <Typography variant="body2" sx={{ color: '#555555' }}>
                        <strong>Signal Range:</strong> [
                        {results.debug_info.unet_signal_min ?? results.debug_info.signal_min},{' '}
                        {results.debug_info.unet_signal_max ?? results.debug_info.signal_max}] mV
                      </Typography>
                    </Grid>
                    <Grid item xs={12} sm={6}>
                      <Typography variant="body2" sx={{ color: '#555555' }}>
                        <strong>Raw Pre-Rules HR:</strong>{' '}
                        {results.debug_info.raw_hr_bpm ?? results.metrics.heart_rate_bpm} bpm
                      </Typography>
                    </Grid>
                    <Grid item xs={12} sm={6}>
                      <Typography variant="body2" sx={{ color: '#555555' }}>
                        <strong>Raw Pre-Rules QRS:</strong>{' '}
                        {results.debug_info.raw_qrs_duration_ms ??
                          results.debug_info.raw_qrs_ms ??
                          results.metrics.qrs_width_ms}{' '}
                        ms
                      </Typography>
                    </Grid>
                    <Grid item xs={12} sm={6}>
                      <Typography variant="body2" sx={{ color: '#555555' }}>
                        <strong>Detected P-Peaks:</strong>{' '}
                        {results.debug_info.raw_num_p_peaks ??
                          results.debug_info.detected_p_peaks ??
                          results.metrics.num_p_peaks}
                      </Typography>
                    </Grid>
                    {results.debug_info.num_orphan_p_peaks !== undefined && (
                      <Grid item xs={12} sm={6}>
                        <Typography variant="body2" sx={{ color: '#555555' }}>
                          <strong>Orphan / Dropped P-Peaks:</strong>{' '}
                          {results.debug_info.num_orphan_p_peaks}
                        </Typography>
                      </Grid>
                    )}
                    {results.debug_info.lead_isolation_info && (
                      <Grid item xs={12}>
                        <Typography variant="body2" sx={{ color: '#006600', fontStyle: 'italic' }}>
                          <strong>Lead Isolation:</strong> {results.debug_info.lead_isolation_info}
                        </Typography>
                      </Grid>
                    )}
                  </Grid>
                </Box>
              )}
            </CardContent>
          </Card>
        )}

        {/* ========================================================================= */}
        {/* Full-Screen Zoom Modal (MUI Dialog)                                      */}
        {/* ========================================================================= */}
        <Dialog
          fullWidth
          maxWidth="xl"
          open={zoomOpen}
          onClose={() => setZoomOpen(false)}
          PaperProps={{
            sx: {
              borderRadius: 3,
              maxHeight: '94vh',
              bgcolor: '#FFFFFF',
              overflow: 'hidden',
              display: 'flex',
              flexDirection: 'column',
            },
          }}
        >
          {/* Dialog Header */}
          <DialogTitle
            sx={{
              p: 2,
              px: 3,
              bgcolor: '#F1F8F1',
              borderBottom: '1px solid #C8E6C9',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <Stack direction="row" spacing={1.5} alignItems="center">
              <FullscreenIcon sx={{ color: '#008000', fontSize: 28 }} />
              <Box>
                <Typography variant="h6" sx={{ fontWeight: 800, color: '#008000', lineHeight: 1.2 }}>
                  AI Vision & Beat-by-Beat Findings (High-DPI Diagnostic View)
                </Typography>
                <Typography variant="caption" sx={{ color: '#666666' }}>
                  {results?.primary_diagnosis} • Inspect P-waves, PR intervals, QRS complexes, and artifact masks
                </Typography>
              </Box>
            </Stack>

            {/* Modal Top Actions */}
            <Stack direction="row" spacing={1} alignItems="center">
              {/* Zoom Scale Buttons */}
              <Stack direction="row" spacing={0.5} sx={{ bgcolor: '#FFFFFF', p: 0.5, borderRadius: 2, border: '1px solid #D7E8D7' }}>
                <Button
                  size="small"
                  variant={zoomScale === 100 ? 'contained' : 'text'}
                  onClick={() => setZoomScale(100)}
                  sx={{
                    px: 1.2,
                    py: 0.3,
                    minWidth: 'auto',
                    fontSize: '0.75rem',
                    bgcolor: zoomScale === 100 ? '#008000' : 'transparent',
                    color: zoomScale === 100 ? '#FFFFFF' : '#333333',
                    fontWeight: 700,
                    textTransform: 'none',
                    '&:hover': { bgcolor: zoomScale === 100 ? '#006600' : '#E8F5E9' },
                  }}
                >
                  Fit (100%)
                </Button>
                <Button
                  size="small"
                  variant={zoomScale === 150 ? 'contained' : 'text'}
                  onClick={() => setZoomScale(150)}
                  sx={{
                    px: 1.2,
                    py: 0.3,
                    minWidth: 'auto',
                    fontSize: '0.75rem',
                    bgcolor: zoomScale === 150 ? '#008000' : 'transparent',
                    color: zoomScale === 150 ? '#FFFFFF' : '#333333',
                    fontWeight: 700,
                    textTransform: 'none',
                    '&:hover': { bgcolor: zoomScale === 150 ? '#006600' : '#E8F5E9' },
                  }}
                >
                  150% Scale
                </Button>
                <Button
                  size="small"
                  variant={zoomScale === 200 ? 'contained' : 'text'}
                  onClick={() => setZoomScale(200)}
                  sx={{
                    px: 1.2,
                    py: 0.3,
                    minWidth: 'auto',
                    fontSize: '0.75rem',
                    bgcolor: zoomScale === 200 ? '#008000' : 'transparent',
                    color: zoomScale === 200 ? '#FFFFFF' : '#333333',
                    fontWeight: 700,
                    textTransform: 'none',
                    '&:hover': { bgcolor: zoomScale === 200 ? '#006600' : '#E8F5E9' },
                  }}
                >
                  200% Zoom
                </Button>
              </Stack>

              <Button
                variant="outlined"
                size="small"
                startIcon={<DownloadIcon />}
                onClick={handleDownloadPreview}
                sx={{
                  borderColor: '#008000',
                  color: '#008000',
                  fontWeight: 700,
                  textTransform: 'none',
                  borderRadius: 2,
                  px: 1.5,
                  py: 0.6,
                  '&:hover': { borderColor: '#006600', bgcolor: '#E8F5E9' },
                }}
              >
                Download
              </Button>

              <IconButton
                onClick={() => setZoomOpen(false)}
                sx={{ color: '#555555', '&:hover': { color: '#D32F2F' } }}
              >
                <CloseIcon />
              </IconButton>
            </Stack>
          </DialogTitle>

          {/* Dialog Scrollable Content */}
          <DialogContent
            sx={{
              p: 2,
              bgcolor: '#F5F5F5',
              overflow: 'auto',
              flex: 1,
              textAlign: 'center',
            }}
          >
            {previewDataUri && (
              <Box
                sx={{
                  display: 'inline-block',
                  minWidth: '100%',
                  textAlign: 'center',
                  p: 1,
                }}
              >
                <img
                  src={previewDataUri}
                  alt="High-DPI Diagnostic Delineation View"
                  style={{
                    width: `${zoomScale}%`,
                    maxWidth: 'none',
                    transition: 'width 0.2s ease-in-out',
                    borderRadius: 4,
                    boxShadow: '0 4px 16px rgba(0,0,0,0.15)',
                    display: 'block',
                    margin: '0 auto',
                  }}
                />
              </Box>
            )}
          </DialogContent>

          {/* Dialog Footer Actions */}
          <DialogActions
            sx={{
              px: 3,
              py: 1.5,
              bgcolor: '#FAFAFA',
              borderTop: '1px solid #EAEAEA',
              justifyContent: 'space-between',
            }}
          >
            <Typography variant="caption" sx={{ color: '#777777' }}>
              Standard 25 mm/s, 10 mm/mV paper scale. Gray areas indicate ignored artifact windows.
            </Typography>
            <Button
              variant="contained"
              onClick={() => setZoomOpen(false)}
              sx={{
                bgcolor: '#008000',
                color: '#FFFFFF',
                fontWeight: 700,
                textTransform: 'none',
                borderRadius: 2,
                px: 3,
                '&:hover': { bgcolor: '#006600' },
              }}
            >
              Close Viewer
            </Button>
          </DialogActions>
        </Dialog>

        {/* Footer Medical Disclaimer */}
        <Box sx={{ mt: 'auto', pt: 4, pb: 2 }}>
          <Alert
            severity="info"
            variant="outlined"
            icon={<WarningAmberIcon sx={{ color: '#008000' }} />}
            sx={{
              bgcolor: '#F9FBF9',
              borderColor: '#008000',
              color: '#333333',
              borderRadius: 2,
              justifyContent: 'center',
              textAlign: 'center',
              '& .MuiAlert-message': {
                width: '100%',
                fontWeight: 500,
                fontSize: '0.88rem',
              },
            }}
          >
            For clinical decision support and educational research. Not a substitute for formal board-certified cardiologist interpretation.
          </Alert>
        </Box>
      </Container>
    </Box>
  );
}
