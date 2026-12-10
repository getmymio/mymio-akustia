export function canRecover(job) {
  return job.retry_available && ['completed', 'failed', 'cancelled'].includes(job.status);
}

export function recoveryPending(job, jobs) {
  return jobs.some(item => item.parent_job_id === job.id && item.recovery_action
    && ['queued', 'running', 'cancelling'].includes(item.status));
}

export function recoveryModes(job) {
  const modes = [];
  if (job.status !== 'completed' && job.resume_stage) modes.push('resume');
  if (job.status === 'failed' && job.failed_stage) modes.push('stage');
  modes.push('retry');
  return modes;
}

export function queueRecovery(request, job, mode) {
  return request('/jobs/' + encodeURIComponent(job.id) + '/recover', { method: 'POST', body: { mode } });
}
