import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { ProjectDataProvider } from './context/ProjectDataContext';
import { AgenticRagPage } from './pages/AgenticRagPage';
import { CvPipelinePage } from './pages/CvPipelinePage';
import { DatasetExplorerPage } from './pages/DatasetExplorerPage';
import { InterviewModePage } from './pages/InterviewModePage';
import { ModelArchitecturePage } from './pages/ModelArchitecturePage';
import { OpenCvPreprocessingPage } from './pages/OpenCvPreprocessingPage';
import { OverviewPage } from './pages/OverviewPage';
import { TrainingEvalPage } from './pages/TrainingEvalPage';

export function App() {
  return (
    <ProjectDataProvider>
      <BrowserRouter>
        <Layout>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/dataset" element={<DatasetExplorerPage />} />
            <Route path="/cv-pipeline" element={<CvPipelinePage />} />
            <Route path="/opencv-preprocessing" element={<OpenCvPreprocessingPage />} />
            <Route path="/model-architecture" element={<ModelArchitecturePage />} />
            <Route path="/training-evaluation" element={<TrainingEvalPage />} />
            <Route path="/rag-auditor" element={<AgenticRagPage />} />
            <Route path="/interview-mode" element={<InterviewModePage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Layout>
      </BrowserRouter>
    </ProjectDataProvider>
  );
}

export default App;
