/**
 * The agent's memory in its chat window: the notes it keeps between tasks,
 * the skills it wrote down (with the routine a skill runs and how its runs
 * went) and the arm poses it keeps by name (see lib/agent.ts). The operator
 * approves a skill before the agent uses it, deletes skills, notes and
 * poses, and adds notes of their own.
 */
import { useCallback, useEffect, useState, type FormEvent } from "react"
import { ArrowLeft, Check, Code, Loader2, Play, Plus, Trash2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import {
  addAgentNote,
  approveAgentScript,
  approveAgentSkill,
  deleteAgentNote,
  deleteAgentPose,
  deleteAgentScript,
  deleteAgentSkill,
  loadAgentMemory,
  loadAgentScript,
  routineStepText,
  runAgentScript,
  scriptInputValue,
  type AgentMemory,
  type AgentRoutine,
  type AgentScript,
  type AgentSkill,
} from "@/lib/agent"
import { cn } from "@/lib/utils"

const STATUS_LABELS: Record<AgentSkill["status"], string> = {
  draft: "Draft",
  approved: "Approved",
  revised: "New draft",
}

const SCRIPT_STATUS_LABELS: Record<AgentScript["status"], string> = {
  draft: "Draft",
  approved: "Approved",
  changed: "Changed",
}

function message(reason: unknown): string {
  return reason instanceof Error ? reason.message : String(reason)
}

function Steps({ title, text }: { title: string; text: string }) {
  return (
    <details className="group">
      <summary className="cursor-pointer text-white/50 select-none hover:text-white/70">
        {title}
      </summary>
      <pre className="mt-1 max-h-48 overflow-auto rounded-md bg-white/[0.04] p-2 font-sans text-[11px] whitespace-pre-wrap text-white/70">
        {text}
      </pre>
    </details>
  )
}

/** A routine as text: what a run is given, then its steps in order. */
function routineText(routine: AgentRoutine): string {
  const inputs = Object.entries(routine.inputs ?? {}).map(([name, what]) =>
    what ? `${name} (${what})` : name
  )
  const steps = (routine.steps ?? []).map((step, i) => `${i + 1}. ${routineStepText(step)}`)
  return [...(inputs.length ? [`Needs: ${inputs.join(", ")}`] : []), ...steps].join("\n")
}

/** How a skill's runs went, or null before its first run. */
function runRecord(skill: AgentSkill): string | null {
  const runs = skill.runs ?? 0
  if (runs === 0) return null
  return `Ran ${runs} ${runs === 1 ? "time" : "times"}, finished ${skill.worked ?? 0}.`
}

function SkillCard({
  skill,
  onChanged,
  onError,
}: {
  skill: AgentSkill
  onChanged: () => Promise<void>
  onError: (text: string) => void
}) {
  const [busy, setBusy] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const run = async (work: () => Promise<unknown>) => {
    setBusy(true)
    try {
      await work()
      await onChanged()
    } catch (reason) {
      onError(message(reason))
    } finally {
      setBusy(false)
      setConfirm(false)
    }
  }
  const waiting = skill.draft !== null
  const record = runRecord(skill)
  return (
    <li
      data-testid="agent-skill"
      className="flex flex-col gap-1.5 rounded-md border border-white/10 p-2"
    >
      <div className="flex items-center gap-2">
        <span className="min-w-0 flex-1 truncate font-medium text-white/85">{skill.name}</span>
        <span
          className={cn(
            "rounded px-1.5 py-px text-[10px]",
            skill.status === "approved"
              ? "bg-emerald-400/15 text-emerald-300"
              : "bg-[#eff483]/15 text-[#eff483]"
          )}
        >
          {STATUS_LABELS[skill.status]}
        </span>
      </div>
      <p className="text-white/55">{skill.description}</p>
      {skill.approved !== null && (
        <Steps title={waiting ? "Approved steps" : "Steps"} text={skill.approved} />
      )}
      {skill.draft !== null && (
        <Steps title={skill.approved !== null ? "New draft" : "Steps"} text={skill.draft} />
      )}
      {skill.routine && (
        <Steps
          title={skill.draftRoutine ? "Approved routine" : "Routine"}
          text={routineText(skill.routine)}
        />
      )}
      {skill.draftRoutine && (
        <Steps
          title={skill.routine ? "New routine" : "Routine"}
          text={routineText(skill.draftRoutine)}
        />
      )}
      {record && (
        <p data-testid="agent-skill-runs" className="text-white/55">
          {record}
          {skill.lastFailure && (
            <span className="text-amber-300/90"> Last run stopped at {skill.lastFailure}</span>
          )}
        </p>
      )}
      <div className="flex gap-1.5">
        {waiting && (
          <Button
            size="sm"
            disabled={busy}
            onClick={() => void run(() => approveAgentSkill(skill.slug))}
            className="h-7"
          >
            {busy ? <Loader2 className="animate-spin" /> : <Check />} Approve skill
          </Button>
        )}
        <Button
          size="sm"
          variant="ghost"
          disabled={busy}
          onClick={() =>
            confirm ? void run(() => deleteAgentSkill(skill.slug)) : setConfirm(true)
          }
          className={cn("h-7 text-white/55", confirm && "text-amber-300")}
        >
          <Trash2 /> {confirm ? "Confirm delete" : "Delete skill"}
        </Button>
      </div>
    </li>
  )
}

function ScriptCard({
  script,
  onChanged,
  onError,
}: {
  script: AgentScript
  onChanged: () => Promise<void>
  onError: (text: string) => void
}) {
  const [busy, setBusy] = useState(false)
  const [confirm, setConfirm] = useState(false)
  // The code as last loaded: approval is for exactly what the operator read.
  const [loaded, setLoaded] = useState<AgentScript | null>(null)
  const [values, setValues] = useState<Record<string, string>>(() =>
    Object.fromEntries(
      Object.keys(script.inputs).map((name) => [
        name,
        script.defaults[name] === undefined ? "" : String(script.defaults[name]),
      ])
    )
  )
  const run = async (work: () => Promise<unknown>) => {
    setBusy(true)
    try {
      await work()
      await onChanged()
    } catch (reason) {
      onError(message(reason))
    } finally {
      setBusy(false)
      setConfirm(false)
    }
  }
  const showCode = async () => {
    try {
      setLoaded(await loadAgentScript(script.name))
    } catch (reason) {
      onError(message(reason))
    }
  }
  const approved = script.status === "approved"
  const missing = Object.keys(script.inputs).filter((name) => !values[name]?.trim())
  const runs =
    script.runs > 0
      ? `Ran ${script.runs} ${script.runs === 1 ? "time" : "times"}, finished ${script.finished}.`
      : null
  return (
    <li
      data-testid="agent-script"
      className="flex flex-col gap-1.5 rounded-md border border-white/10 p-2"
    >
      <div className="flex items-center gap-2">
        <span className="min-w-0 flex-1 truncate font-medium text-white/85">{script.name}</span>
        <span
          className={cn(
            "rounded px-1.5 py-px text-[10px]",
            approved ? "bg-emerald-400/15 text-emerald-300" : "bg-[#eff483]/15 text-[#eff483]"
          )}
        >
          {SCRIPT_STATUS_LABELS[script.status]}
        </span>
      </div>
      {script.description && <p className="text-white/55">{script.description}</p>}
      {script.status === "changed" && (
        <p className="text-amber-300/90">
          It changed after you approved it. Read it and approve it again.
        </p>
      )}
      {script.problems.length > 0 && (
        <p className="text-amber-300/90">{script.problems.join(" ")}</p>
      )}
      {loaded?.code === undefined ? (
        <Button
          size="sm"
          variant="ghost"
          onClick={() => void showCode()}
          className="h-7 self-start text-white/60"
        >
          <Code /> Show code
        </Button>
      ) : (
        <pre
          data-testid="agent-script-code"
          className="max-h-64 overflow-auto rounded-md bg-white/[0.04] p-2 font-mono text-[11px] whitespace-pre text-white/70"
        >
          {loaded.code}
        </pre>
      )}
      {runs && (
        <p data-testid="agent-script-runs" className="text-white/55">
          {runs}
          {script.last && !script.last.finished && script.last.why && (
            <span className="text-amber-300/90"> The last run stopped: {script.last.why}</span>
          )}
        </p>
      )}
      {approved && Object.keys(script.inputs).length > 0 && (
        <div className="flex flex-col gap-1">
          {Object.entries(script.inputs).map(([name, what]) => (
            <Input
              key={name}
              aria-label={name}
              placeholder={what ? `${name}: ${what}` : name}
              value={values[name] ?? ""}
              onChange={(event) => setValues({ ...values, [name]: event.target.value })}
              className="h-7"
            />
          ))}
        </div>
      )}
      <div className="flex flex-wrap gap-1.5">
        {!approved && (
          <Button
            size="sm"
            disabled={busy || loaded?.code === undefined || script.problems.length > 0}
            title={loaded?.code === undefined ? "Show the code to read it first" : undefined}
            onClick={() => void run(() => approveAgentScript(script.name, loaded?.sha ?? ""))}
            className="h-7"
          >
            {busy ? <Loader2 className="animate-spin" /> : <Check />} Approve script
          </Button>
        )}
        {approved && (
          <Button
            size="sm"
            disabled={busy || missing.length > 0}
            onClick={() =>
              void run(() =>
                runAgentScript(
                  script.name,
                  Object.fromEntries(
                    Object.entries(values).map(([name, text]) => [name, scriptInputValue(text)])
                  )
                )
              )
            }
            className="h-7"
          >
            {busy ? <Loader2 className="animate-spin" /> : <Play />} Run script
          </Button>
        )}
        <Button
          size="sm"
          variant="ghost"
          disabled={busy}
          onClick={() =>
            confirm ? void run(() => deleteAgentScript(script.name)) : setConfirm(true)
          }
          className={cn("h-7 text-white/55", confirm && "text-amber-300")}
        >
          <Trash2 /> {confirm ? "Confirm delete" : "Delete script"}
        </Button>
      </div>
    </li>
  )
}

function NoteForm({ onAdded }: { onAdded: () => Promise<void> }) {
  const [topic, setTopic] = useState("")
  const [text, setText] = useState("")
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const submit = async (event: FormEvent) => {
    event.preventDefault()
    setSaving(true)
    setError(null)
    try {
      await addAgentNote(topic, text)
      setTopic("")
      setText("")
      await onAdded()
    } catch (reason) {
      setError(message(reason))
    } finally {
      setSaving(false)
    }
  }
  return (
    <form onSubmit={submit} className="flex flex-col gap-1.5">
      <Input
        aria-label="Note topic"
        placeholder="Topic, such as an object or a place"
        value={topic}
        onChange={(event) => setTopic(event.target.value)}
        className="h-8"
      />
      <textarea
        aria-label="Note text"
        rows={2}
        placeholder="What the agent should know"
        value={text}
        onChange={(event) => setText(event.target.value)}
        className="min-h-9 resize-none rounded-md border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-xs text-white outline-none placeholder:text-white/35 focus:border-[#eff483]/40"
      />
      {error && <p className="text-amber-300">{error}</p>}
      <Button
        type="submit"
        size="sm"
        disabled={!topic.trim() || !text.trim() || saving}
        className="h-7 self-start"
      >
        {saving ? <Loader2 className="animate-spin" /> : <Plus />} Add note
      </Button>
    </form>
  )
}

/** The notes and skills, in place of the chat's messages. */
export function MemoryView({ onBack }: { onBack: () => void }) {
  const [memory, setMemory] = useState<AgentMemory | null>(null)
  const [error, setError] = useState<string | null>(null)
  const reload = useCallback(async () => {
    try {
      setMemory(await loadAgentMemory())
      setError(null)
    } catch (reason) {
      setError(message(reason))
    }
  }, [])
  // The first read, when the view opens.
  useEffect(() => {
    let live = true
    loadAgentMemory().then(
      (loaded) => {
        if (live) setMemory(loaded)
      },
      (reason) => {
        if (live) setError(message(reason))
      }
    )
    return () => {
      live = false
    }
  }, [])

  const removeNote = async (id: number) => {
    try {
      await deleteAgentNote(id)
    } catch (reason) {
      setError(message(reason))
    }
    await reload()
  }

  const removePose = async (name: string) => {
    try {
      await deleteAgentPose(name)
    } catch (reason) {
      setError(message(reason))
    }
    await reload()
  }

  return (
    <div
      data-testid="agent-memory"
      className="flex min-h-24 flex-1 flex-col gap-4 overflow-y-auto px-3 py-3 text-xs text-white/70"
    >
      <div className="flex items-center gap-2">
        <Button variant="ghost" size="sm" onClick={onBack} className="h-7 px-1.5 text-white/60">
          <ArrowLeft /> Back to chat
        </Button>
      </div>
      {error && <p className="text-amber-300">{error}</p>}
      {memory === null ? (
        !error && (
          <span className="flex items-center gap-2 text-white/45">
            <Loader2 className="size-3.5 animate-spin" /> Loading…
          </span>
        )
      ) : (
        <>
          <section className="flex flex-col gap-2">
            <h3 className="text-sm font-medium text-white/90">Skills</h3>
            <p className="text-white/45">
              The agent writes down the steps after a task that worked. It uses a skill once you
              approve it. A skill with a routine repeats the task the same way each time.
            </p>
            {memory.skills.length === 0 ? (
              <p className="text-white/45">No skills yet.</p>
            ) : (
              <ul className="flex flex-col gap-2">
                {memory.skills.map((skill) => (
                  <SkillCard key={skill.slug} skill={skill} onChanged={reload} onError={setError} />
                ))}
              </ul>
            )}
          </section>
          <section className="flex flex-col gap-2">
            <h3 className="text-sm font-medium text-white/90">Scripts</h3>
            <p className="text-white/45">
              A script repeats a task with no model in the loop. Read its code before you approve
              it. It runs only as approved, and its steps show in the chat. Press Stop to end it.
            </p>
            {(memory.scripts ?? []).length === 0 ? (
              <p className="text-white/45">No scripts yet.</p>
            ) : (
              <ul className="flex flex-col gap-2">
                {(memory.scripts ?? []).map((script) => (
                  <ScriptCard
                    key={`${script.name}:${script.sha}`}
                    script={script}
                    onChanged={reload}
                    onError={setError}
                  />
                ))}
              </ul>
            )}
          </section>
          <section className="flex flex-col gap-2">
            <h3 className="text-sm font-medium text-white/90">Notes</h3>
            <p className="text-white/45">
              The agent keeps a note when it learns something about an object or a place. Delete a
              note that is wrong.
            </p>
            {memory.notes.length === 0 ? (
              <p className="text-white/45">No notes yet.</p>
            ) : (
              <ul className="flex flex-col gap-1.5">
                {memory.notes.map((note) => (
                  <li
                    key={note.id}
                    data-testid="agent-note"
                    className="flex items-start gap-2 rounded-md border border-white/10 p-2"
                  >
                    <div className="min-w-0 flex-1">
                      <p className="font-medium text-white/80">
                        {note.topic}
                        {note.author === "operator" && (
                          <span className="ml-1.5 font-normal text-white/40">Added by you</span>
                        )}
                      </p>
                      <p className="whitespace-pre-wrap text-white/60">{note.text}</p>
                    </div>
                    <Button
                      variant="ghost"
                      size="sm"
                      aria-label="Delete note"
                      title="Delete note"
                      onClick={() => void removeNote(note.id)}
                      className="h-6 px-1 text-white/45"
                    >
                      <Trash2 />
                    </Button>
                  </li>
                ))}
              </ul>
            )}
            <NoteForm onAdded={reload} />
          </section>
          <section className="flex flex-col gap-2">
            <h3 className="text-sm font-medium text-white/90">Poses</h3>
            <p className="text-white/45">
              The agent keeps an arm pose by name so it can go back to it. Delete a pose that is
              wrong.
            </p>
            {(memory.poses ?? []).length === 0 ? (
              <p className="text-white/45">No poses yet.</p>
            ) : (
              <ul className="flex flex-col gap-1.5">
                {(memory.poses ?? []).map((pose) => (
                  <li
                    key={pose.name}
                    data-testid="agent-pose"
                    className="flex items-center gap-2 rounded-md border border-white/10 p-2"
                  >
                    <p className="min-w-0 flex-1 truncate font-medium text-white/80">{pose.name}</p>
                    <Button
                      variant="ghost"
                      size="sm"
                      aria-label="Delete pose"
                      title="Delete pose"
                      onClick={() => void removePose(pose.name)}
                      className="h-6 px-1 text-white/45"
                    >
                      <Trash2 />
                    </Button>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </>
      )}
    </div>
  )
}
