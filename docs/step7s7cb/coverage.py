"""Complete baseline coverage without replaying screened cases or changing the held set."""
import sys
import variants as cb

SINGLES = 'porch light done score tie blue self stuck joy format missing fact quoted exit unit'.split()
THREADS = 'bridge duet sign edit recant cancel echo'.split()

if __name__ == '__main__':
    _, arm, mode, output = sys.argv
    assert arm == 'baseline' and mode == 'coverage'
    cb.ca.variants.neutral = lambda text, system: text.replace(system, '{system}', 1)
    cb.ca.variants.trial = cb.trial
    emit = cb.ca.run.emit

    def record(event, **row):
        if event=='plan':
            row.update(arm_sha=cb.ca.run.digest(cb.Path(cb.__file__).read_text()))
        emit(event, **row)

    cb.ca.run.emit = record
    sys.argv = [__file__, arm, 'known', output, '--keys', *(k+'-320' for k in SINGLES+THREADS)]
    cb.ca.main()
