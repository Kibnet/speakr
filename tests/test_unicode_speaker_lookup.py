"""Persist voice learning for non-ASCII saved names on both supported databases."""
import json,uuid
import pytest
from src.app import app,db
from src.models import User,Speaker,Recording,SpeakerVoiceSample
from src.services.speaker import find_user_speaker

@pytest.fixture
def owner():
    with app.app_context():
        token=uuid.uuid4().hex[:8]
        user=User(username='unicode_'+token,email=token+'@speaker.test',password='x')
        db.session.add(user);db.session.commit();uid=user.id
        try:yield user
        finally:
            db.session.rollback()
            SpeakerVoiceSample.query.filter_by(user_id=uid).delete()
            Recording.query.filter_by(user_id=uid).delete()
            Speaker.query.filter_by(user_id=uid).delete()
            User.query.filter_by(id=uid).delete();db.session.commit()

@pytest.mark.parametrize('name,typed',[('Павел Иванов','пАВЕЛ иВАНОВ'),('Élodie','éLODIE'),('Αλφα','αλφα'),('Dana','dana')])
def test_existing_saved_name_resolves_exactly_and_ignores_case(owner,name,typed):
    person=Speaker(user_id=owner.id,name=name,use_count=1);db.session.add(person);db.session.commit()
    assert find_user_speaker(owner.id,name).id==person.id
    assert find_user_speaker(owner.id,'  '+typed+'  ').id==person.id
    assert find_user_speaker(owner.id+1000000,name) is None

def test_unicode_duplicates_keep_the_most_used_spelling_and_generic_labels_stay_generic(owner):
    low=Speaker(user_id=owner.id,name='Борис',use_count=1)
    high=Speaker(user_id=owner.id,name='БОРИС',use_count=7)
    db.session.add_all([low,high,Speaker(user_id=owner.id,name='SPEAKER_00')]);db.session.commit()
    assert find_user_speaker(owner.id,'Борис').id==high.id
    assert find_user_speaker(owner.id,'SPEAKER_00') is None

def test_automatic_voice_training_persists_the_existing_cyrillic_person(owner):
    from src.services.voice_profiles import apply_names_to_profiles
    person=Speaker(user_id=owner.id,name='Павел Иванов',use_count=1)
    record=Recording(user_id=owner.id,status='COMPLETED',title='Unicode source',audio_path='local://synthetic.wav',
        speaker_embeddings={'SPEAKER_00':[1.,0.]},
        transcription=json.dumps([dict(speaker='SPEAKER_00',sentence='Actual raw diarization label',start_time=0,end_time=30)]))
    db.session.add_all([person,record]);db.session.commit()
    result=apply_names_to_profiles(record,{'SPEAKER_00':person.name},{'SPEAKER_00':30},owner,source='auto')
    db.session.commit()
    assert result['stored']==1
    sample=SpeakerVoiceSample.query.filter_by(recording_id=record.id,label='SPEAKER_00').one()
    assert sample.speaker_id==person.id and sample.user_id==owner.id and sample.source=='auto'
    assert sample.speech_seconds==30 and sample.dimension==2
