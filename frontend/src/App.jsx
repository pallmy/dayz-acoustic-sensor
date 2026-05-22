export default function App() {
  const data = {
    voted: 'movement',
    confidence: 0.84,
    direction: 'LEFT',
    pan_smooth: -0.12,
    rms_kalman: 0.012,
    crest: 4.3,
    flatness: 0.22,
    low: 12,
    mid: 8,
    high: 2,
    alerts: [
      { time: '22:41:02', label: 'movement' },
      { time: '22:41:05', label: 'footstep' },
      { time: '22:41:09', label: 'gunshot' }
    ]
  }

  const threatColors = {
    silence: 'border-zinc-500 bg-zinc-900/30 text-zinc-300',
    ambient: 'border-green-500 bg-green-500/10 text-green-300',
    movement: 'border-yellow-500 bg-yellow-500/10 text-yellow-300',
    footstep: 'border-orange-500 bg-orange-500/10 text-orange-300',
    zombie: 'border-purple-500 bg-purple-500/10 text-purple-300',
    gunshot: 'border-red-500 bg-red-500/10 text-red-300',
    explosion: 'border-pink-500 bg-pink-500/10 text-pink-300'
  }

  const color = threatColors[data.voted] || threatColors.ambient

  return (
    <div className="w-screen h-screen bg-red-500/20 overflow-hidden font-mono text-white p-6 pointer-events-none">

      <div className="absolute top-6 right-6 w-[340px] space-y-4">

        <div className={`backdrop-blur-md border rounded-3xl p-5 shadow-2xl ${color}`}>
          <div className="text-xs uppercase tracking-[0.25em] opacity-70 mb-2">
            Acoustic Threat Detection
          </div>

          <div className="text-4xl font-black uppercase leading-none">
            {data.voted}
          </div>

          <div className="mt-3 flex items-center justify-between text-sm">
            <span>{data.direction}</span>
            <span>{Math.round(data.confidence * 100)}%</span>
          </div>

          <div className="mt-4 h-2 bg-white/10 rounded-full overflow-hidden">
            <div
              className="h-full bg-white rounded-full transition-all duration-150"
              style={{ width: `${data.confidence * 100}%` }}
            />
          </div>
        </div>

        <div className="backdrop-blur-md bg-black/40 border border-white/10 rounded-3xl p-4 shadow-xl">
          <div className="text-xs uppercase tracking-[0.25em] opacity-60 mb-4">
            Sensor Metrics
          </div>

          <div className="space-y-3 text-sm">

            <Metric label="RMS" value={data.rms_kalman.toFixed(4)} />
            <Metric label="Crest" value={data.crest.toFixed(2)} />
            <Metric label="Flatness" value={data.flatness.toFixed(2)} />
            <Metric label="Pan" value={data.pan_smooth.toFixed(3)} />

          </div>
        </div>
      </div>

      <div className="absolute bottom-6 left-6 w-[420px] backdrop-blur-md bg-black/40 border border-white/10 rounded-3xl p-4 shadow-xl">

        <div className="text-xs uppercase tracking-[0.25em] opacity-60 mb-4">
          Frequency Energy
        </div>

        <div className="space-y-4">
          <Bar label="LOW" value={data.low} max={20} />
          <Bar label="MID" value={data.mid} max={20} />
          <Bar label="HIGH" value={data.high} max={20} />
        </div>
      </div>

      <div className="absolute bottom-6 right-6 w-[340px] backdrop-blur-md bg-black/40 border border-white/10 rounded-3xl p-4 shadow-xl">

        <div className="text-xs uppercase tracking-[0.25em] opacity-60 mb-4">
          Alert Feed
        </div>

        <div className="space-y-2 text-sm">
          {data.alerts.map((a, i) => (
            <div
              key={i}
              className="flex items-center justify-between bg-white/5 rounded-xl px-3 py-2"
            >
              <span className="uppercase">{a.label}</span>
              <span className="opacity-50">{a.time}</span>
            </div>
          ))}
        </div>
      </div>

      <div className="absolute bottom-44 left-1/2 -translate-x-1/2 w-[500px]">

        <div className="backdrop-blur-md bg-black/40 border border-white/10 rounded-3xl px-6 py-5 shadow-xl">

          <div className="text-xs uppercase tracking-[0.25em] opacity-60 mb-5 text-center">
            Stereo Direction
          </div>

          <div className="relative h-10 flex items-center justify-between text-sm opacity-70">
            <span>LEFT</span>
            <span>CENTER</span>
            <span>RIGHT</span>

            <div
              className="absolute top-1/2 -translate-y-1/2 w-5 h-5 rounded-full bg-white shadow-2xl transition-all duration-150"
              style={{
                left: `${50 + data.pan_smooth * 300}%`,
                transform: 'translate(-50%, -50%)'
              }}
            />
          </div>
        </div>
      </div>
    </div>
  )
}

function Metric({ label, value }) {
  return (
    <div className="flex items-center justify-between">
      <span className="opacity-60">{label}</span>
      <span>{value}</span>
    </div>
  )
}

function Bar({ label, value, max }) {
  const width = Math.min((value / max) * 100, 100)

  return (
    <div>
      <div className="flex items-center justify-between mb-1 text-xs opacity-70">
        <span>{label}</span>
        <span>{value.toFixed(1)}</span>
      </div>

      <div className="h-3 bg-white/10 rounded-full overflow-hidden">
        <div
          className="h-full bg-white rounded-full transition-all duration-150"
          style={{ width: `${width}%` }}
        />
      </div>
    </div>
  )
}