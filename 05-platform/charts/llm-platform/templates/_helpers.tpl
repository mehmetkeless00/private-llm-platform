{{/* Labels shared by every object of one app. */}}
{{- define "llm-platform.labels" -}}
app.kubernetes.io/name: {{ .name }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/part-of: llm-platform
app.kubernetes.io/version: {{ .root.Values.image.tag | quote }}
app.kubernetes.io/managed-by: {{ .root.Release.Service }}
helm.sh/chart: {{ .root.Chart.Name }}-{{ .root.Chart.Version }}
{{- end }}

{{/* Selector labels: must never change after the first install (immutable). */}}
{{- define "llm-platform.selector" -}}
app.kubernetes.io/name: {{ .name }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
{{- end }}

{{/* In-cluster URL of Ollama: FQDN, because Ollama rejects the short Host "ollama". */}}
{{- define "llm-platform.ollamaUrl" -}}
http://ollama.{{ .Release.Namespace }}.svc.cluster.local:{{ .Values.ollama.external.port }}
{{- end }}
