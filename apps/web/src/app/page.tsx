import { ClinicalStatus } from "@/components/clinical-status";
import { WorkspaceShell } from "@/components/workspace-shell";

export default function HomePage() {
  return (
    <WorkspaceShell>
      <ClinicalStatus />
    </WorkspaceShell>
  );
}
