import axios from 'axios';

const apiClient = axios.create({
  baseURL: 'http://127.0.0.1:8000',
  timeout: 60000,
});

export const analyzeECG = async (file, samplingRate = 500) => {
  const formData = new FormData();
  formData.append('file', file);

  const response = await apiClient.post('/api/analyze-ecg', formData, {
    params: {
      sampling_rate: samplingRate,
    },
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });

  return response.data;
};

export const analyzeImage = async (file) => {
  const formData = new FormData();
  formData.append('file', file);

  const response = await apiClient.post('/api/analyze-image', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });

  return response.data;
};

export const generateRhythm = async (rhythmType = 'normal') => {
  const response = await apiClient.get('/api/generate-rhythm', {
    params: {
      type: rhythmType,
    },
  });
  return response.data;
};

export const analyzeBatchECG = async (files) => {
  const formData = new FormData();
  files.forEach((f) => formData.append('files', f));

  const response = await apiClient.post('/api/analyze-batch', formData, {
    timeout: 180000,
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });
  return response.data;
};

export default apiClient;
