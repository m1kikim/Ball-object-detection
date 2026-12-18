create table if not exists public.models (
  id text primary key,
  name text not null,
  class_name text not null,
  onnx_path text not null,
  source_url text,
  license text,
  precision double precision,
  recall double precision,
  f1_score double precision,
  map50 double precision,
  map50_95 double precision,
  updated_at timestamptz default now()
);

create table if not exists public.detection_runs (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  model_id text not null references public.models(id),
  source_type text not null check (source_type in ('upload', 'webcam')),
  confidence_threshold double precision not null,
  iou_threshold double precision not null,
  inference_ms integer not null,
  detection_count integer not null,
  detections_json jsonb not null default '[]'::jsonb,
  created_at timestamptz default now()
);

alter table public.models enable row level security;
alter table public.detection_runs enable row level security;

create policy if not exists "models_public_read"
  on public.models for select
  using (true);

create policy if not exists "runs_owner_select"
  on public.detection_runs for select
  using (auth.uid() = user_id);

create policy if not exists "runs_owner_insert"
  on public.detection_runs for insert
  with check (auth.uid() = user_id);